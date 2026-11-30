// node site/parity.js < matrices.json  ->  solutions as JSON (for tests/test_site.py)
const { solve2x2 } = require("./solver.js");
const input = JSON.parse(require("fs").readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(input.map(solve2x2)));
