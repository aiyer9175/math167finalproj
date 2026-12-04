// node site/parity_read.js < [{A, p}, ...]  ->  plan matrices as JSON (for tests/test_site.py)
const { planMatrix } = require("./solver.js");
const input = JSON.parse(require("fs").readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(input.map(x => planMatrix(x.A, x.p))));
