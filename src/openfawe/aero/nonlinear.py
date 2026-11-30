"""OpenFAWE safeguarded Newton solution of an unchanged circulation closure.

This selects a numerical root finder, not a different aerodynamic model.
Finite-difference Newton follows the approach used in KiteFAST VSM.f90;
domain-aware backtracking is an OpenFAWE safeguard. No SciPy dependency.
"""

import json
import numpy as np


class NonlinearSolveError(RuntimeError):
    """No admissible, decreasing Newton step or no converged circulation root."""

    def __init__(self, message, *, iterations=None, diagnostics=None):
        super().__init__(message)
        self.iterations = iterations
        self.diagnostics = diagnostics


def solve_newton(target, initial, settings, *, jacobian=None, diagnostics=None):
    """Return only a root satisfying the caller's original residual tolerances.

    ``target(gamma)`` must reject invalid physical states with ValueError.
    Trial states outside that domain are rejected, never clipped or accepted.
    The caller validates shape/finite input before entering this function.
    A Jacobian callback returns d(target-Gamma)/dGamma at accepted iterates.
    Callback errors are input errors and are never retried as FD or Picard.
    Optional diagnostics receive actual iterates without changing acceptance.
    """
    if jacobian is not None and not callable(jacobian):
        raise ValueError('Newton Jacobian callback must be callable')
    if settings.jacobian != 'finite_difference' and jacobian is None:
        raise ValueError('selected Newton Jacobian requires a callback')
    if diagnostics is not None and not isinstance(diagnostics, dict):
        raise ValueError('Newton diagnostics must be a dictionary')
    if diagnostics is not None:
        diagnostics.clear()
    gamma = np.array(initial, dtype=float, copy=True)

    def failure(message, iteration):
        return NonlinearSolveError(message, iterations=iteration, diagnostics=diagnostics)

    def observe(updates):
        if diagnostics is not None:
            diagnostics.update(updates=updates, circulation=gamma.copy(), residual=error.copy(),
                               merit=float(error@error))

    def residual(value):
        result = np.asarray(target(value)) - value
        if result.shape != gamma.shape or not np.isfinite(result).all():
            raise ValueError('invalid nonlinear circulation residual')
        return result

    error = residual(gamma)
    observe(0)
    for iteration in range(1, settings.max_iterations + 1):
        maximum = float(np.max(np.abs(error)))
        limit = settings.absolute_tolerance + settings.relative_tolerance * float(np.mean(np.abs(gamma)))
        if maximum <= limit:
            return gamma, iteration
        if jacobian is None:
            matrix = np.empty((len(gamma), len(gamma)))
            for j in range(len(gamma)):
                step = np.cbrt(np.finfo(float).eps) * max(1., abs(gamma[j]))
                for shrink in range(12):
                    delta = np.zeros_like(gamma)
                    delta[j] = step * 2.**-shrink
                    try:
                        matrix[:, j] = (residual(gamma + delta) - error) / delta[j]
                        break
                    except ValueError:
                        try:
                            matrix[:, j] = (error - residual(gamma - delta)) / delta[j]
                            break
                        except ValueError:
                            continue
                else:
                    raise failure('Newton derivative has no admissible perturbation', iteration)
        else:
            value = np.asarray(jacobian(gamma))
            if value.dtype.kind not in 'fiu' or value.shape != (len(gamma), len(gamma)) or not np.isfinite(value).all():
                raise ValueError('invalid Newton Jacobian callback result')
            matrix = np.asarray(value, dtype=float)
        linear_solve = 'solve'
        try:
            direction = np.linalg.solve(matrix, -error)
        except np.linalg.LinAlgError:
            linear_solve = 'lstsq'
            try:
                direction = np.linalg.lstsq(matrix, -error, rcond=None)[0]
            except np.linalg.LinAlgError as linear_failure:
                raise NonlinearSolveError('Newton linear algebra failed', iterations=iteration,
                                          diagnostics=diagnostics) from linear_failure
        merit = float(error @ error)
        domain_rejected = no_decrease = 0
        if diagnostics is not None:
            diagnostics.update(jacobian=matrix.copy(), direction=direction.copy(),
                               linearization_circulation=gamma.copy(), linear_solve=linear_solve)
        for reduction in range(32):
            fraction = 2.**-reduction
            trial = gamma + fraction * direction
            try:
                trial_error = residual(trial)
            except ValueError:
                domain_rejected += 1
                continue
            if float(trial_error @ trial_error) <= (1. - 1e-4 * fraction) * merit:
                gamma, error = trial, trial_error
                observe(iteration)
                break
            no_decrease += 1
        else:
            if diagnostics is not None:
                diagnostics.update(domain_rejected=domain_rejected, no_decrease=no_decrease)
            raise failure(f'Newton line search failed at residual {maximum:g} m^2/s', iteration)
        if diagnostics is not None:
            diagnostics.setdefault('history', []).append(dict(update=iteration,
                accepted_fraction=fraction, domain_rejected=domain_rejected, no_decrease=no_decrease))
    # The final allowed update is a candidate too; do not report its old residual.
    maximum = float(np.max(np.abs(error)))
    limit = settings.absolute_tolerance + settings.relative_tolerance * float(np.mean(np.abs(gamma)))
    if maximum <= limit:
        return gamma, iteration
    raise failure(f'Newton failed after {iteration} iterations: residual {maximum:g} > {limit:g} m^2/s', iteration)


class HybridSolveError(NonlinearSolveError):
    """All declared attempts failed; the caller must not advance its state.

    ``last_residual`` (OF-0010 P5d; an attachment only, the message is unchanged) is the residual
    target(Gamma) - Gamma at the final iterate of the last Picard attempt that ended 'exhausted'
    (one value per unknown; ``last_residual_relaxation`` is that attempt's relaxation), or None
    when no Picard attempt ended so (every one ended 'domain_error' or 'nonfinite').
    """

    def __init__(self, attempts, *, diagnostics=None, last_residual=None, last_residual_relaxation=None):
        self.attempts_json = json.dumps(attempts, sort_keys=True, allow_nan=False)
        self.last_residual = last_residual
        self.last_residual_relaxation = last_residual_relaxation
        super().__init__('Newton/Picard attempts exhausted: '+self.attempts_json, diagnostics=diagnostics)


class HybridLoadReevaluationError(NonlinearSolveError):
    """Preserve a successful root's trace when the load reevaluation rejects it."""

    def __init__(self, trace_json, residual, limit, *, diagnostics=None):
        self.solver_trace_json = trace_json
        self.residual, self.limit = residual, limit
        super().__init__(f'hybrid load-evaluation residual {residual:g} > {limit:g} m^2/s; '
                         f'accepted solver trace: {trace_json}', diagnostics=diagnostics)


def solve_newton_picard(target, initial, settings, *, jacobian=None, diagnostics=None):
    """Opt-in Newton-first residual-root selection, with deterministic retries.

    Each Picard attempt restarts at the unchanged original seed. This is an
    algebraic selection policy, not a physical stability or uniqueness test.
    Budgets count updates; the last allowed update is checked for acceptance.
    """
    seed = np.array(initial, dtype=float, copy=True)
    if seed.ndim != 1 or not seed.size or not np.isfinite(seed).all():
        raise ValueError('invalid hybrid circulation seed')

    def residual(value):
        error = np.asarray(target(value))-value
        if error.shape != seed.shape or not np.isfinite(error).all():
            raise ValueError('invalid nonlinear circulation residual')
        return error

    def metrics(value, error):
        return (float(np.max(abs(error))), float(settings.absolute_tolerance+
                settings.relative_tolerance*np.mean(abs(value))))

    # Invalid input is not a convergence failure and must not trigger retries.
    residual(seed)
    attempts = []

    def accepted(value, iterations, attempt):
        maximum, limit = metrics(value, residual(value))
        if maximum > limit:
            raise ValueError('hybrid result failed original residual criterion')
        attempt.update(status='accepted', iterations=iterations,
                       residual_m2_s=maximum, residual_limit_m2_s=limit)
        attempts.append(attempt)
        trace = dict(schema='newton_picard_v1', policy='newton_first_residual_root_v1',
            selected_solver=attempt['solver'], relaxation=attempt.get('relaxation', 0.),
            fallback_used=attempt['solver']=='picard', attempts=attempts,
            delta_seed_linf_m2_s=float(np.max(abs(value-seed))),
            stability='not_enforced; offline active-segment diagnostic required')
        if settings.jacobian != 'finite_difference':
            trace['jacobian'] = settings.jacobian
            trace['updates'] = (diagnostics['updates'] if attempt['solver']=='newton'
                                else iterations-1)
        return value, iterations, json.dumps(trace, sort_keys=True, allow_nan=False)

    try:
        if settings.jacobian != 'finite_difference' and diagnostics is None:
            diagnostics = {}
        gamma, iterations = solve_newton(target, seed, settings, jacobian=jacobian, diagnostics=diagnostics)
    except NonlinearSolveError as error:
        attempts.append(dict(solver='newton', status='failed', iterations=error.iterations,
                             message=str(error)))
    else:
        return accepted(gamma, iterations, dict(solver='newton'))
    last_residual = last_relaxation = None             # OF-0010 P5d: attachments of the error only
    for relaxation in settings.fallback_relaxations:
        gamma = seed.copy()
        attempt = dict(solver='picard', relaxation=relaxation)
        for update in range(settings.fallback_max_iterations+1):
            try:
                error = residual(gamma)
                maximum, limit = metrics(gamma, error)
            except (ValueError, FloatingPointError) as error:
                attempt.update(status='domain_error', iterations=update+1, message=str(error))
                break
            if maximum <= limit:
                return accepted(gamma, update+1, attempt)
            if update == settings.fallback_max_iterations:
                attempt.update(status='exhausted', iterations=update+1,
                               residual_m2_s=maximum, residual_limit_m2_s=limit)
                last_residual, last_relaxation = np.array(error, dtype=float, copy=True), relaxation
                break
            with np.errstate(over='ignore', invalid='ignore'):
                gamma = gamma+relaxation*error
            if not np.isfinite(gamma).all():
                attempt.update(status='nonfinite', iterations=update+1)
                break
        attempts.append(attempt)
    raise HybridSolveError(attempts, diagnostics=diagnostics, last_residual=last_residual,
                           last_residual_relaxation=last_relaxation)


ANDERSON_MEMORY, ANDERSON_RESTART = 5, 10.0      # OF-0017 D2/D3 (fixed before any run; not settings)
# OF-0017 D4 (opt-in solver names; no SolveSettings field, so other records are unchanged): name -> (start, memory)
NEWTON_ANDERSON_SOLVERS = {'newton_anderson': ('seed', ANDERSON_MEMORY),
                           'newton_anderson_best': ('newton_best', ANDERSON_MEMORY),
                           'newton_anderson_m10': ('seed', 10),
                           'newton_anderson_best_m10': ('newton_best', 10)}


def _rp_anderson(evaluate, seed, relaxation, max_evals, limit_of, memory=ANDERSON_MEMORY, restart=ANDERSON_RESTART):
    """OF-0017 D3: Walker & Ni (2011, SIAM J. Numer. Anal. 49(4):1715-1735) Algorithm AA on the relaxed Picard map
    G(x) = x + relaxation r(x), least squares by QR over the last ``memory`` differences (no more than the unknowns);
    an accelerated point whose panel regimes differ anywhere from the current point's is discarded, the memory cleared
    and the plain step taken instead; a residual infinity norm above ``restart`` times the best so far clears the
    memory. ``evaluate(x)`` -> (r(x), regimes or None) counts as one evaluation. Returns (x, info) with info's
    status 'accepted', 'exhausted', 'domain_error' or 'nonfinite' and the evaluation, rejection and restart counts.
    Bit for bit the arithmetic of ``docs/tasks/OF-0017-hover-a2-20261124/a3_select.rp_anderson`` (D3-1)."""
    calls = 0

    def ev(x):
        nonlocal calls
        calls += 1
        return evaluate(x)
    x = np.array(seed, dtype=float)
    info = dict(rejected=0, restarts=0)
    try:
        r, reg = ev(x)
    except (ValueError, FloatingPointError) as error:
        return x, dict(info, status='domain_error', iterations=calls, message=str(error), residual=None)
    best = float(np.max(np.abs(r)))
    dF, dG, f_prev, g_prev = [], [], None, None
    while True:
        norm = float(np.max(np.abs(r)))
        if norm <= limit_of(x):
            return x, dict(info, status='accepted', iterations=calls, residual=r)
        if calls >= max_evals:
            return x, dict(info, status='exhausted', iterations=calls, residual=r)
        if norm > restart*best:
            dF, dG, f_prev, g_prev = [], [], None, None
            info['restarts'] += 1
        best = min(best, norm)
        f = relaxation*r
        g = x + f
        if f_prev is not None:
            dF.append(f - f_prev)
            dG.append(g - g_prev)
            if len(dF) > min(memory, len(x)):
                dF.pop(0)
                dG.pop(0)
        f_prev, g_prev = f, g
        candidate = g
        if dF:
            A = np.column_stack(dF)
            Q, R = np.linalg.qr(A)
            keep = np.abs(np.diag(R)) > 1e-14*max(1.0, float(np.max(np.abs(np.diag(R)))))
            if not keep.all():
                cols = [i for i in range(len(dF)) if keep[i]]
                dF, dG = [dF[i] for i in cols], [dG[i] for i in cols]
                A = np.column_stack(dF) if dF else None
                Q, R = (np.linalg.qr(A) if A is not None else (None, None))
            if A is not None:
                candidate = g - np.column_stack(dG)@np.linalg.solve(R, Q.T@f)
        if not np.isfinite(candidate).all():
            return x, dict(info, status='nonfinite', iterations=calls, residual=r)
        try:
            r_new, reg_new = ev(candidate)
            if candidate is not g and reg is not None and not np.array_equal(reg_new, reg):
                info['rejected'] += 1
                dF, dG, f_prev, g_prev = [], [], None, None
                if calls >= max_evals:
                    return x, dict(info, status='exhausted', iterations=calls, residual=r)
                candidate = g
                r_new, reg_new = ev(g)
        except (ValueError, FloatingPointError) as error:
            return x, dict(info, status='domain_error', iterations=calls, message=str(error), residual=None)
        x, r, reg = candidate, r_new, reg_new


def solve_newton_anderson(target, initial, settings, *, jacobian=None, diagnostics=None, regime=None,
                          anderson_start='seed', anderson_memory=ANDERSON_MEMORY, continuation=None):
    """Opt-in (OF-0017 D3, ``settings.solver == 'newton_anderson'``): Newton first exactly as
    ``solve_newton_picard``; on Newton's failure, for each declared fallback relaxation in turn, the regime-preserving
    Anderson acceleration of the relaxed Picard map from the unchanged original seed, up to
    ``fallback_max_iterations`` residual evaluations. ``regime(value)`` -> (target(value), the panels' regimes) from
    one closure evaluation (None: the plain acceleration). Returns (root, iterations of the accepted attempt, trace
    JSON) as ``solve_newton_picard``; failure raises ``HybridSolveError`` with the last exhausted attempt's residual.
    An algebraic root selection, not a physical stability or uniqueness test.

    OF-0017 D4 (opt-in; the defaults are D3 bit for bit): ``anderson_start='newton_best'`` starts the acceleration
    from the point of least residual infinity norm among the seed and every point at which Newton evaluated the
    target (observed only, Newton itself unchanged; the earliest such point on ties), ``anderson_memory`` sets Walker
    & Ni's m. Non-default values are written to the trace as ``anderson_start`` and ``anderson_memory``.

    OF-0017 D6 (opt-in; None: as before, bit for bit): ``continuation()`` is tried after Newton fails and before the
    Anderson attempts; it returns (root, iterations, info) with ``info['stages']`` and ``info['stage_iterations']``, or
    raises ``NonlinearSolveError`` (the attempt is then recorded as failed and Anderson runs from the seed as before).
    Its root is accepted only by the original residual criterion; ``iterations`` is the sum over its stages."""
    if anderson_start not in ('seed', 'newton_best'):
        raise ValueError("anderson_start must be 'seed' or 'newton_best'")
    if type(anderson_memory) is not int or anderson_memory < 1:
        raise ValueError('anderson_memory must be a positive integer')
    seed = np.array(initial, dtype=float, copy=True)
    if seed.ndim != 1 or not seed.size or not np.isfinite(seed).all():
        raise ValueError('invalid hybrid circulation seed')

    def evaluate(value):
        if regime is None:
            out, reg = target(value), None
        else:
            out, reg = regime(value)
        error = np.asarray(out)-value
        if error.shape != seed.shape or not np.isfinite(error).all():
            raise ValueError('invalid nonlinear circulation residual')
        return error, reg

    def limit_of(value):
        return float(settings.absolute_tolerance+settings.relative_tolerance*np.mean(abs(value)))

    evaluate(seed)                                      # invalid input is not a convergence failure
    attempts = []

    def accepted(value, iterations, attempt):
        error, _ = evaluate(value)
        maximum, limit = float(np.max(abs(error))), limit_of(value)
        if maximum > limit:
            raise ValueError('hybrid result failed original residual criterion')
        attempt.update(status='accepted', iterations=iterations, residual_m2_s=maximum, residual_limit_m2_s=limit)
        attempts.append(attempt)
        trace = dict(schema='newton_anderson_v1', policy='newton_first_regime_preserving_anderson_v1',
            selected_solver=attempt['solver'], relaxation=attempt.get('relaxation', 0.),  # D6: 0 for 'continuation'
            fallback_used=attempt['solver']=='anderson', attempts=attempts,
            delta_seed_linf_m2_s=float(np.max(abs(value-seed))),
            stability='not_enforced; offline active-segment diagnostic required')
        if (anderson_start, anderson_memory) != ('seed', ANDERSON_MEMORY):       # OF-0017 D4: only when not D3
            trace.update(anderson_start=anderson_start, anderson_memory=anderson_memory)
        if settings.jacobian != 'finite_difference':
            trace['jacobian'] = settings.jacobian
            trace['updates'] = (diagnostics['updates'] if attempt['solver']=='newton' else
                                iterations-attempt['stages'] if attempt['solver']=='continuation' else iterations-1)
        return value, iterations, json.dumps(trace, sort_keys=True, allow_nan=False)

    best = None
    newton_target = target
    if anderson_start == 'newton_best':                      # OF-0017 D4: observe Newton's evaluations only
        best = [float(np.max(np.abs(np.asarray(target(seed))-seed))), seed.copy()]

        def newton_target(value):
            out = target(value)
            norm = float(np.max(np.abs(np.asarray(out)-value)))
            if np.isfinite(norm) and norm < best[0]:
                best[0], best[1] = norm, np.array(value, dtype=float, copy=True)
            return out
    try:
        if settings.jacobian != 'finite_difference' and diagnostics is None:
            diagnostics = {}
        gamma, iterations = solve_newton(newton_target, seed, settings, jacobian=jacobian, diagnostics=diagnostics)
    except NonlinearSolveError as error:
        attempts.append(dict(solver='newton', status='failed', iterations=error.iterations, message=str(error)))
    else:
        return accepted(gamma, iterations, dict(solver='newton'))
    if continuation is not None:                             # OF-0017 D6: along the lag weights, before Anderson
        try:
            gamma, iterations, info = continuation()
        except (NonlinearSolveError, ValueError) as error:  # ValueError: a stage left the closure's domain
            attempts.append(dict(solver='continuation',
                                 status='failed' if isinstance(error, NonlinearSolveError) else 'domain_error',
                                 iterations=max(1, int(getattr(error, 'iterations', None) or 1)),
                                 stages=int(getattr(error, 'stages', 0)),
                                 stage_iterations=list(getattr(error, 'stage_iterations', [])), message=str(error)))
        else:
            attempt = dict(solver='continuation', stages=int(info['stages']),
                           stage_iterations=[int(k) for k in info['stage_iterations']])
            try:
                return accepted(gamma, iterations, attempt)
            except ValueError as error:                  # the last stage's root fails the original criterion
                attempt.update(status='failed', iterations=iterations, message=str(error))
                attempts.append(attempt)
    start = seed if best is None else best[1]
    last_residual = last_relaxation = None
    for relaxation in settings.fallback_relaxations:
        gamma, info = _rp_anderson(evaluate, start, relaxation, settings.fallback_max_iterations, limit_of,
                                   memory=anderson_memory)
        attempt = dict(solver='anderson', relaxation=relaxation, memory=anderson_memory,
                       rejected=info['rejected'], restarts=info['restarts'])
        if info['status'] == 'accepted':
            return accepted(gamma, info['iterations'], attempt)
        attempt.update(status=info['status'], iterations=info['iterations'])
        if 'message' in info:
            attempt['message'] = info['message']
        if info['status'] == 'exhausted':
            maximum = float(np.max(np.abs(info['residual'])))
            attempt.update(residual_m2_s=maximum, residual_limit_m2_s=limit_of(gamma))
            last_residual, last_relaxation = np.array(info['residual'], dtype=float, copy=True), relaxation
        attempts.append(attempt)
    raise HybridSolveError(attempts, diagnostics=diagnostics, last_residual=last_residual,
                           last_residual_relaxation=last_relaxation)


def section_solver_trace(trace_json, polar, alpha, residual, limit):
    """Add exact table-segment identifiers without altering the root."""
    if trace_json is None:
        return None
    trace = json.loads(trace_json)
    trace['final_residual_m2_s'] = residual
    trace['final_residual_limit_m2_s'] = limit
    tables = getattr(polar, 'polars', None)
    if tables is None and hasattr(polar, 'alpha_deg'):
        tables = [polar]*len(alpha)
    if tables is not None:
        trace['polar_segment_indices'] = [int(np.clip(np.searchsorted(p.alpha_deg, a,
            side='right')-1, 0, len(p.alpha_deg)-2)) for p,a in zip(tables, np.rad2deg(alpha))]
        trace['polar_outside_table'] = [bool(a < p.alpha_deg[0] or a > p.alpha_deg[-1])
                                        for p,a in zip(tables, np.rad2deg(alpha))]
        trace['polar_segment_convention'] = ('right-hand in-table segment; outside-table indices identify '
            'the terminal interval only; clamped coefficients have zero slope outside the table')
    return json.dumps(trace, sort_keys=True, allow_nan=False)


def validate_solver_trace(trace_json, residual, limit, panels):
    """Reject inconsistent optional metadata; legacy frames need no trace."""
    try:
        trace = json.loads(trace_json)
    except (TypeError, ValueError) as error:
        raise ValueError('invalid circulation solver trace JSON') from error
    if not isinstance(trace, dict):
        raise ValueError('circulation solver trace must be an object')
    if (trace.get('schema'), trace.get('policy')) not in (
            ('newton_picard_v1', 'newton_first_residual_root_v1'),
            ('newton_v1', 'newton_residual_root_v1'),
            ('newton_anderson_v1', 'newton_first_regime_preserving_anderson_v1')):
        raise ValueError('unknown circulation solver trace')
    retry = 'anderson' if trace['schema'] == 'newton_anderson_v1' else 'picard'     # OF-0017 D3
    continued = retry == 'anderson' and len(trace.get('attempts', [])) > 1 and isinstance(trace['attempts'][1], dict) and \
        trace['attempts'][1].get('solver') == 'continuation'                          # OF-0017 D6: second, at most once
    if trace.get('jacobian', 'finite_difference') not in ('finite_difference','active_segment'):
        raise ValueError('unknown solver trace Jacobian')
    if 'updates' in trace and (type(trace['updates']) is not int or trace['updates'] < 0):
        raise ValueError('invalid Newton update count')
    if (trace['schema']=='newton_v1' or trace.get('jacobian')=='active_segment') and (
            'jacobian' not in trace or 'updates' not in trace):
        raise ValueError('explicit Newton trace lacks derivative/update provenance')
    attempts = trace.get('attempts', [])
    if (not isinstance(attempts,list) or not attempts or
            any(not isinstance(x,dict) for x in attempts) or attempts[-1].get('status') != 'accepted'):
        raise ValueError('solver trace has no final accepted attempt')
    def finite_number(value):
        return type(value) in (int,float) and np.isfinite(value)
    if attempts[0].get('solver') != 'newton':
        raise ValueError('solver trace must begin with Newton')
    if trace['schema']=='newton_v1' and len(attempts)!=1:
        raise ValueError('plain Newton trace cannot contain retries')
    for index, attempt in enumerate(attempts):
        if index and attempt.get('solver') != retry and not (continued and index == 1):
            raise ValueError('only Picard retries may follow Newton' if retry == 'picard' else
                             'only Anderson retries may follow Newton in a newton_anderson trace')
        if continued and index == 1:                   # OF-0017 D6: the continuation's stages
            stages, counts = attempt.get('stages'), attempt.get('stage_iterations')
            if (type(stages) is not int or stages < 2 or not isinstance(counts, list) or len(counts) > stages
                    or any(type(k) is not int or k < 1 for k in counts)
                    or (attempt.get('status') == 'accepted' and (len(counts) != stages
                                                                 or attempt.get('iterations') != sum(counts)))):
                raise ValueError('invalid continuation attempt in trace')
        if index < len(attempts)-1 and attempt.get('status') not in ('failed','domain_error','exhausted','nonfinite'):
            raise ValueError('invalid failed solver attempt status')
        iterations=attempt.get('iterations')
        if iterations is not None and (type(iterations) is not int or iterations < 1):
            raise ValueError('invalid solver attempt iteration count')
        if index and not (continued and index == 1):
            omega=attempt.get('relaxation')
            if not finite_number(omega) or not 0 < omega <= .1:
                raise ValueError('invalid Picard relaxation in trace')
    last = attempts[-1]
    if 'updates' in trace:
        iterations=last.get('iterations')
        if type(iterations) is not int:
            raise ValueError('invalid solver attempt iteration count')
        allowed=((iterations-1,iterations) if last.get('solver')=='newton' else
                 (iterations-last.get('stages', 0),) if last.get('solver')=='continuation' else (iterations-1,))
        if trace['updates'] not in allowed:
            raise ValueError('solver updates contradict iteration count')
    if (not finite_number(last.get('residual_m2_s')) or not finite_number(last.get('residual_limit_m2_s'))
            or not finite_number(trace.get('relaxation'))
            or trace['relaxation'] != last.get('relaxation',0.)
            or type(trace.get('fallback_used')) is not bool
            or type(last.get('iterations')) is not int):
        raise ValueError('invalid accepted solver attempt metadata')
    if (last.get('solver') not in (('newton', retry, 'continuation') if continued else ('newton', retry))
            or trace.get('selected_solver') != last['solver']
            or trace.get('fallback_used') != (last['solver']==retry)
            or trace.get('final_residual_m2_s') != residual
            or trace.get('final_residual_limit_m2_s') != limit
            or last['residual_limit_m2_s'] <= 0
            or not 0 <= last.get('residual_m2_s', -1) <= last.get('residual_limit_m2_s', -2)):
        raise ValueError('solver trace contradicts accepted circulation frame')
    if any(x.get('status')=='accepted' for x in attempts[:-1]):
        raise ValueError('solver trace continued after accepting a root')
    if not finite_number(trace.get('delta_seed_linf_m2_s')) or trace['delta_seed_linf_m2_s'] < 0:
        raise ValueError('invalid solver seed distance')
    segments = trace.get('polar_segment_indices')
    if segments is not None and (not isinstance(segments,list) or len(segments)!=panels or
            any(type(i) is not int or i<0 for i in segments)):
        raise ValueError('invalid solver polar-segment metadata')
    outside=trace.get('polar_outside_table')
    if outside is not None and (not isinstance(outside,list) or len(outside)!=panels
                               or any(type(value) is not bool for value in outside)):
        raise ValueError('invalid solver polar-outside-table metadata')
    return trace
