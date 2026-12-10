"""Fastest-path solver for a batch of grid mazes.

Reads the only /input/<id>.in file and writes /output/<id>.out with one
answer per maze: the minimum 4-directional steps from S to E, or -1.

Method: bitset breadth-first search.  Each maze's open cells become one
Python integer (one bit per cell), so a whole BFS layer expands with a
few big-integer shifts and ANDs executed in C.  Column-edge masks stop
horizontal shifts wrapping between rows.  Wall-dense corridor mazes,
whose paths run to thousands of layers over few open cells, instead
take a scalar BFS over a wall-padded flat grid, which is faster there.
"""

import os

# '#' -> '0' (wall); '.', 'S', 'E' -> '1' (open), for int(..., 2).
_TABLE = bytes.maketrans(b"#.SE", b"0111")


def solve(data):
    tokens = data.split()
    t = int(tokens[0])
    idx = 1
    answers = []
    masks = {}  # (rows, cols) -> (not_left_edge, not_right_edge)
    for _ in range(t):
        rows = int(tokens[idx])
        cols = int(tokens[idx + 1])
        idx += 2
        lines = tokens[idx:idx + rows]
        idx += rows
        grid = b"".join(lines)
        n = rows * cols
        if grid.count(35) * 100 > n * 47:
            # Corridor maze: scalar BFS on a wall-padded flat grid.
            width = cols + 2
            cells = bytearray(b"#" * ((rows + 2) * width))
            for r, line in enumerate(lines):
                at = (r + 1) * width + 1
                cells[at:at + cols] = line
            pos = grid.find(83)
            start = (pos // cols + 1) * width + pos % cols + 1
            pos = grid.find(69)
            target = (pos // cols + 1) * width + pos % cols + 1
            cells[start] = 35
            queue = [start]
            head = 0
            dist = 0
            found = -1
            while head < len(queue):
                for _ in range(len(queue) - head):
                    p = queue[head]
                    head += 1
                    if p == target:
                        found = dist
                        head = len(queue)
                        break
                    nb = p - 1
                    if cells[nb] != 35:
                        cells[nb] = 35
                        queue.append(nb)
                    nb = p + 1
                    if cells[nb] != 35:
                        cells[nb] = 35
                        queue.append(nb)
                    nb = p - width
                    if cells[nb] != 35:
                        cells[nb] = 35
                        queue.append(nb)
                    nb = p + width
                    if cells[nb] != 35:
                        cells[nb] = 35
                        queue.append(nb)
                if found >= 0:
                    break
                dist += 1
            answers.append(str(found))
            continue
        open_cells = int(grid.translate(_TABLE), 2)
        start = 1 << (n - 1 - grid.find(83))   # 'S'
        target = 1 << (n - 1 - grid.find(69))  # 'E'
        key = (rows, cols)
        edge = masks.get(key)
        if edge is None:
            # Bits at one column edge: a geometric series with ratio
            # 2**cols; the other edge is that series shifted across.
            right = ((1 << n) - 1) // ((1 << cols) - 1)
            edge = (~(right << (cols - 1)), ~right)
            masks[key] = edge
        not_left, not_right = edge
        remaining = open_cells ^ start
        frontier = start
        dist = 0
        while frontier:
            if frontier & target:
                break
            frontier = (
                ((frontier & not_left) << 1)
                | ((frontier & not_right) >> 1)
                | (frontier << cols)
                | (frontier >> cols)
            ) & remaining
            remaining ^= frontier
            dist += 1
        else:
            dist = -1
        answers.append(str(dist))
    return "\n".join(answers) + "\n"


def main():
    name = next(f for f in os.listdir("/input") if f.endswith(".in"))
    with open("/input/" + name, "rb") as handle:
        data = handle.read()
    os.makedirs("/output", exist_ok=True)
    with open("/output/" + name[:-3] + ".out", "w") as handle:
        handle.write(solve(data))


if __name__ == "__main__":
    main()
