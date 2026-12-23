"""Network's split node/coupling step in the selected IEEE MPFR context."""
import ast
import csv
import operator
import gmpy2 as g
from native_sync import make_step

F = g.mpfr


def _uniform(seed, node, axis):
    """Same 53 random bits as rand01 in network_session.cpp."""
    def splitmix(x):
        mask = (1 << 64)-1
        x = (x + 0x9E3779B97F4A7C15) & mask
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        return x ^ (x >> 31)
    bits = splitmix(splitmix(seed ^ (node * 0x100000001B3)) ^ axis)
    return g.mul_2exp(F(bits >> 11), -53)


def _formula(text, width, scalar, link=False):
    """Bind the equation parser's v_i, u_i and K slots without executing Python."""
    if not 0 < len(text) <= 2048:
        raise ValueError("Invalid Network expression length")
    text = text.replace("^", "**")
    binary = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.Div: operator.truediv, ast.Pow: operator.pow}
    unary = {"abs": abs, "sqrt": g.sqrt, "exp": g.exp, "log": g.log, "log10": g.log10,
             "sin": g.sin, "cos": g.cos, "tan": g.tan, "asin": g.asin, "acos": g.acos,
             "atan": g.atan, "sinh": g.sinh, "cosh": g.cosh, "tanh": g.tanh}

    def bind(node):
        if isinstance(node, ast.Name):
            name = node.id
            if name == "pi":
                pi = g.const_pi()
                return lambda v, u, w: pi
            if name == "K" and link:
                return lambda v, u, w: w
            if name[0] in ("vu" if link else "v") and name[1:].isdigit():
                i = int(name[1:])
                if i < width:
                    return (lambda v, u, w: v[i]) if name[0] == "v" else (lambda v, u, w: u[i])
        elif isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = scalar(ast.get_source_segment(text, node))
            node.scalar = value
            return lambda v, u, w: value
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            fn = bind(node.operand)
            return fn if isinstance(node.op, ast.UAdd) else (lambda v, u, w: -fn(v, u, w))
        elif isinstance(node, ast.BinOp) and type(node.op) in binary:
            op = binary[type(node.op)]
            a, b = bind(node.left), bind(node.right)
            return lambda v, u, w: op(a(v, u, w), b(v, u, w))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            if node.func.id in unary and len(node.args) == 1:
                op, fn = unary[node.func.id], bind(node.args[0])
                return lambda v, u, w: op(fn(v, u, w))
            if node.func.id == "pow" and len(node.args) == 2:
                a, b = map(bind, node.args)
                return lambda v, u, w: a(v, u, w) ** b(v, u, w)
        raise ValueError("Unsupported Network expression (autonomous equations only): " + text[:128])

    tree = ast.parse(text, mode="eval").body
    fn = bind(tree)
    if link:
        fn.tree = tree
    return fn


def _nodes(pb, scalar):
    j = pb.job
    spread = scalar(j.get("spread", "0"))
    seed = int(j.get("random_seed", "1"))
    nodes = []
    records = j["nodes"].split("|")
    if not 1 <= pb.n <= (8388608 if "neural_schedule" in j else 256) or len(records) != pb.n or seed < 0:
        raise ValueError("Check Network node count and seed")
    for i, record in enumerate(records):
        own, *fields = record.split(";")
        mask = int(own, 2 if own.startswith("0b") else 10)
        if (len(fields) < pb.dims or (nodes and len(fields) != len(nodes[0]))
                or not 0 <= mask < 1 << pb.dims):
            raise ValueError("Invalid Network node fields")
        values = [scalar(f.strip()) for f in fields]
        for k in range(pb.dims):
            if spread and not (mask & (1 << k)):
                values[k] += spread * (2*_uniform(seed, i, k) - 1)
        nodes.append(tuple(values))
    return nodes


def _incoming(pb, width, scalar):
    j = pb.job
    laws = []
    for record in j.get("laws", "").split("|"):
        parts = record.split(";") if record else ["0"]*pb.dims
        if len(parts) != pb.dims:
            raise ValueError("Wrong number of Network coupling expressions")
        laws.append([(k, _formula(text, width, scalar, True))
                     for k, text in enumerate(parts) if text != "0"])
    incoming = [[] for _ in range(pb.n)]
    for record in j.get("edges", "").split("|"):
        if not record:
            continue
        src, dst, bidir, law, raw = record.split(";")
        src, dst, law = int(src), int(dst), int(law)
        if (not 0 <= src < pb.n or not 0 <= dst < pb.n or bidir not in ("0", "1")
                or not 0 <= law < len(laws)):
            raise ValueError("Invalid Network edge or coupling law")
        if src == dst and "neural_schedule" not in j:
            continue
        weight = pb.a["coupling"] * scalar(raw.strip())
        incoming[dst].append((src, weight, laws[law]))
        if bidir == "1":
            incoming[src].append((dst, weight, laws[law]))
    if j.get("normalize", "1") == "1":
        for i, arcs in enumerate(incoming):
            incoming[i] = [(src, w/len(arcs), law) for src, w, law in arcs]
    return incoming


def rows(pb, progress, scalar, vectors=None):
    if pb.io != pb.bits or g.get_context().precision != g.ieee(pb.bits).precision:
        raise ValueError("Network requires a full precision IEEE context")
    if pb.steps < 1:
        raise ValueError("Network duration must cover at least one full step")
    limit = int(pb.job.get("max_points", "20000"))
    if limit < 2 or pb.job.get("normalize", "1") not in ("0", "1"):
        raise ValueError("Check Network point limit and normalization")
    stride = max(pb.stride, (pb.steps + limit - 2)//(limit - 1))
    points = 1 + pb.steps//stride
    if points*pb.n > 8388608:
        raise ValueError("Network exceeds 8388608 output rows. Increase sampling stride.")
    nodes = _nodes(pb, scalar)
    width = len(nodes[0])
    incoming = _incoming(pb, width, scalar)
    symmetry = None
    if vectors is None:
        equations = [_formula(pb.job["rhs_"+axis], width, scalar) for axis in "xyz"[:pb.dims]]
        step = make_step(pb)
    elif "node_s" in pb.job:
        symmetry = [scalar(text.strip()) for text in pb.job["node_s"].split(";")]
        if len(symmetry) != pb.n:
            raise ValueError("Check Network symmetry settings")
    h, maximum = pb.a["h"], pb.a["maximum"]
    status = [0]*pb.n
    zero, nan = F(0), F("nan")
    total = pb.transient + pb.steps
    interval = max(1, 512//(pb.n + sum(map(len, incoming))))

    def advance(i,batch):
        node = nodes[i]
        params = node[pb.dims:]

        def rhs(x):
            v = tuple(x) + params
            return tuple(fn(v, None, None) for fn in equations)

        # All arcs read pre-step values, even when i > src or the chosen
        # integrator evaluates the local RHS at several intermediate states.
        coupling = [zero]*pb.dims
        for src, weight, law in incoming[i]:
            for k, fn in law:
                coupling[k] += fn(node, nodes[src], weight)
        if vectors is None:
            local = step(rhs, node[:pb.dims], h)
        elif batch is not None:
            if batch[i] is None:
                status[i]=1
                return node
            local=batch[i][0]
        else:
            try:
                options = {"symmetry": symmetry[i]} if "node_s" in pb.job else {}
                local = pb.step(node[:pb.dims], params, h, t=(done-1)*h, **options)
            except ArithmeticError:
                status[i] = 1
                return node
        updated = tuple(x + h*c for x, c in zip(local, coupling))
        norm = sum(map(abs, updated), zero)
        if not g.is_finite(norm) or (maximum and norm > maximum):
            status[i] = 1
        return updated + params

    def sample(index, diverged):
        time = h*(pb.transient + index*stride)
        for i, node in enumerate(nodes):
            values = (nan,)*pb.dims if diverged else node[:pb.dims]
            if vectors is not None:
                vectors.writerow((index, i, time, zero, *values))
            x, y, z = (values + (zero, zero))[:3]
            yield index, i, time, zero, x, y, status[i], z

    recorded = 0
    gpu = None
    if vectors is not None and pb.cuda:
        import cuda_network
        gpu = cuda_network.samples(pb,progress,nodes,incoming,stride,status,symmetry)
    if gpu is not None:
        for _,nodes in gpu:
            yield from sample(recorded, False)
            recorded += 1
    else:
        for done in range(total+1):
            if done % interval == 0 and not progress(done*100//total):
                raise RuntimeError("Cancelled")
            if done:
                batch = None
                if vectors is not None and pb.cuda and not pb.adaptive:
                    # The input graph stays immutable until every coupling has read
                    # its old endpoints. Advance all local KRS states in parallel.
                    batch = []
                    chunk = pb._batch_size(1)
                    for first in range(0,pb.n,chunk):
                        seeds = [(nodes[i][:pb.dims],pb._values(nodes[i][pb.dims:],
                                  symmetry[i] if symmetry is not None else None),h,(done-1)*h,maximum)
                                 for i in range(first,min(first+chunk,pb.n))]
                        batch.extend(pb._kernel().series_batch(seeds,1))
                nodes = [advance(i,batch) for i in range(pb.n)]
                if any(status):
                    break
            if done >= pb.transient and (done-pb.transient) % stride == 0:
                yield from sample(recorded, False)
                recorded += 1
    # A single diverged node halts the entire network. Match the shape of the
    # native graph buffer, including missing points after the last valid state.
    for index in range(recorded, points):
        yield from sample(index, True)
    if pb.folder:
        with (pb.folder/"network.csv").open("x", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(("node", "status", "points", "stride", "h", "t0", "dt", "recorded"))
            for i, code in enumerate(status):
                writer.writerow((i, code, points, stride, h, h*pb.transient, h*stride, recorded))
