"""OpenFAST input files as text that can be read, shown and edited without losing anything (OF-0011 revision 6, O-3).

The file is kept as its original lines (bytes decoded one to one, line endings kept). Reading finds the entries;
editing replaces one token in its line and leaves every other character as it was; writing an unedited file gives the
original bytes. So a file read and written back is the file OpenFAST read before, and an edited one differs only in
the values changed (revision 6, O-3: read - write - read gives the same content; unchanged files give bitwise the same
driver results).

What is recognised (enough for HydroDyn, SeaState, MoorDyn v2 and ElastoDyn files of OpenFAST v5):

* scalars: lines "value  Name  [- description]" (the value may be a quoted string), and matrix entries whose name
  follows the first row ("0 0 0 0 0 0   AddCLin" and the rows below without a name);
* HydroDyn-style tables: a count scalar (NJoints, NMembers, ...) followed by a header line, a units line and that many
  rows (``COUNTED``);
* MoorDyn v2 sections: a "---- TITLE ----" line followed by a header line, a units line and rows up to the next "---"
  line (LINE TYPES, POINTS, LINES, ...), the OPTIONS section ("value name" rows) and the OUTPUTS list (up to END).
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

TOKEN = re.compile(r'"[^"]*"|\S+')
NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_()]*$")
NUMBER = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eEdD][-+]?\d+)?$")

# HydroDyn (v5) counted tables: count scalar -> number of header lines between the count and the rows
COUNTED = ("NAxCoef", "NJoints", "NPropSetsCyl", "NPropSetsRec", "NCoefDpthCyl", "NCoefDpthRec", "NCoefMembersCyl",
           "NCoefMembersRec", "NMembers", "NFillGroups", "NMGDepths", "NMOutputs")
MOORDYN_SECTIONS = ("LINE TYPES", "ROD TYPES", "BODIES", "RODS", "POINTS", "CONNECTION PROPERTIES", "LINES", "OPTIONS",
                    "OUTPUTS", "LINE DICTIONARY", "NODE PROPERTIES", "LINE PROPERTIES", "SOLVER OPTIONS")


def _is_value(tok):
    t = tok.strip()
    return bool(NUMBER.match(t)) or (t.startswith('"') and t.endswith('"')) or t.lower() in ("true", "false",
                                                                                             "default", "none")


def tokens(line):
    """(start, end, text) of each token; a quoted string is one token."""
    return [(m.start(), m.end(), m.group(0)) for m in TOKEN.finditer(line)]


@dataclass
class Table:
    key: str
    columns: list
    units: list
    rows: list                                  # list of lists of token texts
    row_lines: list                             # line index of each row
    header_line: int = None

    def column(self, name):
        i = self.columns.index(name)
        return [r[i] if i < len(r) else None for r in self.rows]

    def records(self):
        return [dict(zip(self.columns, r)) for r in self.rows]


@dataclass
class OpenFASTText:
    lines: list                                 # original lines, line endings kept
    path: str = None
    scalars: dict = field(default_factory=dict)          # name -> (line index, token index)
    matrices: dict = field(default_factory=dict)         # name -> ([line indices], values in the first row)
    tables: dict = field(default_factory=dict)           # key -> Table

    # ------------------------------------------------------------------ reading
    @classmethod
    def read(cls, path):
        raw = Path(path).read_bytes().decode("latin-1")
        f = cls(raw.splitlines(keepends=True), str(path))
        f._parse()
        return f

    @classmethod
    def from_text(cls, text):
        f = cls(text.splitlines(keepends=True))
        f._parse()
        return f

    def text(self):
        return "".join(self.lines)

    def write(self, path):
        Path(path).write_bytes(self.text().encode("latin-1"))

    def _content(self, i):
        return self.lines[i].rstrip("\r\n")

    def _parse(self):
        n = len(self.lines)
        i = 0
        while i < n:
            line = self._content(i)
            stripped = line.strip()
            if stripped.startswith("---") or stripped.startswith("==="):
                title = stripped.strip("-= ").upper()
                sec = next((s for s in MOORDYN_SECTIONS if title.startswith(s)), None)
                if sec is not None:
                    i = self._moordyn_section(sec, i + 1)
                    continue
                i += 1
                continue
            toks = [t[2] for t in tokens(line)]
            k = 0
            while k < len(toks) and _is_value(toks[k]):
                k += 1
            if 0 < k < len(toks) and NAME.match(toks[k]) and toks[k] not in self.scalars:
                name = toks[k]
                if k == 1:
                    self.scalars[name] = (i, 0)
                    if name in COUNTED and NUMBER.match(toks[0]):
                        i = self._counted(name, int(float(toks[0])), i + 1)
                        continue
                    rows = [i]                                  # a vector written one value per line (AddF0)
                    j = i + 1
                    while j < n:
                        tj = [t[2] for t in tokens(self._content(j))]
                        if len(tj) == 1 and NUMBER.match(tj[0]):
                            rows.append(j)
                            j += 1
                        else:
                            break
                    if len(rows) > 1:
                        self.matrices[name] = (rows, 1)
                        i = j
                        continue
                else:
                    rows = [i]
                    j = i + 1
                    while j < n:
                        tj = [t[2] for t in tokens(self._content(j))]
                        if tj and len(tj) == k and all(_is_value(t) for t in tj):
                            rows.append(j)
                            j += 1
                        else:
                            break
                    self.matrices[name] = (rows, k)
                    i = j
                    continue
            i += 1

    def _counted(self, name, count, i):
        header = [t[2] for t in tokens(self._content(i))]
        units = [t[2] for t in tokens(self._content(i + 1))] if i + 1 < len(self.lines) else []
        rows, idx = [], []
        j = i + 2
        while len(rows) < count and j < len(self.lines):
            toks = [t[2] for t in tokens(self._content(j))]
            if toks:
                rows.append(toks)
                idx.append(j)
            j += 1
        self.tables[name] = Table(name, header, units, rows, idx, header_line=i)
        return j

    def _moordyn_section(self, sec, i):
        n = len(self.lines)
        if sec in ("OPTIONS", "SOLVER OPTIONS"):
            rows, idx = [], []
            while i < n and not self._content(i).strip().startswith("---"):
                toks = [t[2] for t in tokens(self._content(i))]
                if len(toks) >= 2:
                    rows.append(toks[:2])
                    idx.append(i)
                    self.scalars.setdefault(toks[1], (i, 0))
                i += 1
            self.tables[sec] = Table(sec, ["value", "name"], ["", ""], rows, idx)
            return i
        if sec == "OUTPUTS":
            rows, idx = [], []
            while i < n and not self._content(i).strip().startswith("---"):
                toks = [t[2] for t in tokens(self._content(i))]
                if toks and toks[0].upper() == "END":
                    i += 1
                    break
                if toks:
                    rows.append(toks)
                    idx.append(i)
                i += 1
            self.tables[sec] = Table(sec, ["channels"], [""], rows, idx)
            return i
        header = [t[2] for t in tokens(self._content(i))] if i < n else []
        units = [t[2] for t in tokens(self._content(i + 1))] if i + 1 < n else []
        rows, idx = [], []
        j = i + 2
        while j < n and not self._content(j).strip().startswith("---"):
            toks = [t[2] for t in tokens(self._content(j))]
            if toks:
                rows.append(toks)
                idx.append(j)
            j += 1
        self.tables[sec] = Table(sec, header, units, rows, idx, header_line=i)
        return j

    # ------------------------------------------------------------------ values
    def scalar(self, name):
        i, k = self.scalars[name]
        return tokens(self._content(i))[k][2]

    def number(self, name):
        return float(self.scalar(name).replace("d", "e").replace("D", "e"))

    def matrix(self, name):
        rows, k = self.matrices[name]
        return [[t[2] for t in tokens(self._content(i))][:k] for i in rows]

    def set_matrix(self, name, row, column, text):
        rows, k = self.matrices[name]
        if not 0 <= column < k:
            raise IndexError(f"{name}: column {column} of {k}")
        self._replace(rows[row], column, str(text))

    # ------------------------------------------------------------------ editing
    def _replace(self, i, k, text):
        line = self.lines[i]
        body = line.rstrip("\r\n")
        end = line[len(body):]
        s, e, _ = tokens(body)[k]
        self.lines[i] = body[:s] + text + body[e:] + end

    def set_scalar(self, name, text):
        i, k = self.scalars[name]
        self._replace(i, k, str(text))

    def set_cell(self, key, row, column, text):
        t = self.tables[key]
        c = t.columns.index(column) if isinstance(column, str) else int(column)
        self._replace(t.row_lines[row], c, str(text))
        t.rows[row][c] = str(text)


def moordyn_geometry(f):
    """Points (id, attachment, x, y, z), lines (id, type, end A, end B, length, segments) and line types (name, diameter,
    mass per length, EA) of a MoorDyn v2 file, as numbers where they are numbers."""
    pts = [dict(id=int(r[0]), attachment=r[1], xyz=[float(r[2]), float(r[3]), float(r[4])])
           for r in (f.tables["POINTS"].rows if "POINTS" in f.tables else [])]
    lines = [dict(id=int(r[0]), type=r[1], a=r[2], b=r[3], length=float(r[4]), segments=int(r[5]))
             for r in (f.tables["LINES"].rows if "LINES" in f.tables else [])]           # v2 column order
    types = []
    tt = f.tables.get("LINE TYPES")
    if tt is not None:
        for r in tt.rows:
            types.append(dict(name=r[0], diameter=float(r[1]), mass=float(r[2]), EA=r[3]))
    return dict(points=pts, lines=lines, types=types)


def hydrodyn_geometry(f):
    """Joints (id -> x, y, z), members (id, joint 1, joint 2, property set 1, 2, division size) and cylindrical
    properties (id -> diameter, thickness) of a HydroDyn file."""
    joints = {int(r[0]): [float(r[1]), float(r[2]), float(r[3])] for r in f.tables["NJoints"].rows}
    props = {int(r[0]): dict(diameter=float(r[1]), thickness=float(r[2])) for r in f.tables["NPropSetsCyl"].rows}
    t = f.tables["NMembers"]
    d = t.columns.index("MDivSize") if "MDivSize" in t.columns else None
    members = [dict(id=int(r[0]), joints=(int(r[1]), int(r[2])), props=(int(r[3]), int(r[4])),
                    div=float(r[d]) if d is not None else None) for r in t.rows]
    return dict(joints=joints, members=members, cylinders=props)
