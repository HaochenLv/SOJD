"""Directed graph validation and route construction."""
from collections import defaultdict, deque
from fractions import Fraction


def integer(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def rational(value):
    if isinstance(value, bool):
        raise ValueError("Boolean values are not rational coefficients")
    if isinstance(value, dict):
        value = Fraction(integer(value["numerator"], "numerator"),
                         integer(value["denominator"], "denominator", 1))
    else:
        value = Fraction(str(value)) if isinstance(value, float) else Fraction(value)
    if value < 0:
        raise ValueError("Expected a nonnegative rational coefficient")
    return value


def ratio(value):
    value = Fraction(value)
    return {"numerator": value.numerator, "denominator": value.denominator}


def ident(value):
    if not isinstance(value, str) or not value:
        raise ValueError("Resource identifiers must be nonempty strings")
    return value


def network(spec, sites):
    links = {}
    adjacency = defaultdict(list)
    reverse = defaultdict(list)
    nodes = set(sites)
    for eid, row in sorted(spec["links"].items()):
        source, target = ident(row["src"]), ident(row["dst"])
        if source == target or rational(row["capacity_bps"]) == 0:
            raise ValueError("A physical link must connect two distinct nodes at positive capacity")
        rational(row.get("background_bps", 0))
        links[ident(eid)] = dict(row)
        nodes.update((source, target))
        adjacency[source].append((target, eid))
        reverse[target].append(source)
    return links, tuple(sorted(nodes)), {v: tuple(sorted(adjacency[v])) for v in nodes}, dict(reverse)


def shortest_distance(domain, dst):
    distances = {dst: 0}
    queue = deque([dst])
    while queue:
        vertex = queue.popleft()
        for source in domain["reverse"].get(vertex, ()):
            if source not in distances:
                distances[source] = distances[vertex] + 1
                queue.append(source)
    return distances


def simple_routes(domain, src, dst, route_mode="all"):
    """Enumerate simple directed routes, including the empty local route.

    'shortest' pins one lexicographic minimum-hop route; 'equal_hop' retains
    every minimum-hop route; 'all' retains all simple routes. Parallel edges
    stay distinct. Vertex sequence breaks ties before edge identifier.
    """
    if route_mode not in ("all", "shortest", "equal_hop"):
        raise ValueError("Unknown physical route mode")
    if src not in domain["nodes"] or dst not in domain["nodes"]:
        raise ValueError("Logical message endpoints must be physical nodes")
    if src == dst:
        return ((),)
    distances = shortest_distance(domain, dst)
    if src not in distances:
        return ()
    if route_mode == "shortest":
        route = []
        while src != dst:
            nxt, edge = next((nxt, edge) for nxt, edge in domain["adjacency"][src]
                             if distances.get(nxt) == distances[src] - 1)
            route.append(edge)
            src = nxt
        return (tuple(route),)
    paths = []
    stack = [(src, (), (src,))]
    while stack:
        current, path, vertices = stack.pop()
        if current == dst:
            paths.append((vertices, path))
            continue
        for nxt, edge in reversed(domain["adjacency"][current]):
            if nxt in vertices or nxt not in distances:
                continue
            if route_mode == "equal_hop" and distances[nxt] != distances[current] - 1:
                continue
            stack.append((nxt, (*path, edge), (*vertices, nxt)))
    return tuple(path for _, path in sorted(paths))
