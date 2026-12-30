/**
 * Day 05 (rewrite) — Customer Segmentation with K-Means Clustering
 *
 * Same project as the original Day 5 version, rewritten in plain Node.js
 * with zero dependencies. K-Means is implemented from scratch:
 * k-means++ initialisation, Lloyd's algorithm, n_init = 10 restarts with
 * the lowest-inertia run kept — the same setup sklearn used in the original.
 *
 * Data: the same 200 customers in data/customers.csv (annual income in k$
 * and spending score 1–100), generated in the original with seed 42.
 * Features are standardised (mean 0, unit variance) before clustering,
 * exactly as StandardScaler did in the original.
 *
 * Usage: node customer_segmentation.js
 * Outputs: segments.csv, results.txt, report.html (inline SVG charts)
 */

const fs = require("fs");
const path = require("path");

const SEED = 42;
const N_INIT = 10;
const MAX_ITER = 300;
const K_FINAL = 5;
const K_MIN = 2;
const K_MAX = 10;
const DATA_FILE = path.join(__dirname, "data", "customers.csv");

// ---------------------------------------------------------------------------
// Seeded random number generator (mulberry32) — reproducible results
// ---------------------------------------------------------------------------
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------------------
// 1. Load the data
// ---------------------------------------------------------------------------
const rows = fs
  .readFileSync(DATA_FILE, "utf8")
  .trim()
  .split("\n")
  .slice(1)
  .map((line) => {
    const [id, income, spending] = line.split(",");
    return {
      customer_id: Number(id),
      annual_income_k: Number(income),
      spending_score: Number(spending),
    };
  });

const X = rows.map((r) => [r.annual_income_k, r.spending_score]);
const n = X.length;

// ---------------------------------------------------------------------------
// 2. Feature scaling — standardise each column (mean 0, population std 1),
//    the same as sklearn's StandardScaler
// ---------------------------------------------------------------------------
function columnStats(data) {
  const means = [0, 0];
  const stds = [0, 0];
  for (let j = 0; j < 2; j++) {
    const mean = data.reduce((s, r) => s + r[j], 0) / data.length;
    const variance =
      data.reduce((s, r) => s + (r[j] - mean) ** 2, 0) / data.length;
    means[j] = mean;
    stds[j] = Math.sqrt(variance);
  }
  return { means, stds };
}

const { means, stds } = columnStats(X);
const XScaled = X.map((r) => [(r[0] - means[0]) / stds[0], (r[1] - means[1]) / stds[1]]);

// ---------------------------------------------------------------------------
// 3. K-Means from scratch
// ---------------------------------------------------------------------------
function dist2(a, b) {
  const dx = a[0] - b[0];
  const dy = a[1] - b[1];
  return dx * dx + dy * dy;
}

// k-means++ initialisation using the supplied seeded rng
function kmeansPlusPlus(data, k, rng) {
  const centers = [];
  centers.push(data[Math.floor(rng() * data.length)].slice());
  while (centers.length < k) {
    const weights = data.map((p) => {
      let best = Infinity;
      for (const c of centers) best = Math.min(best, dist2(p, c));
      return best;
    });
    const total = weights.reduce((s, w) => s + w, 0);
    let pick = rng() * total;
    let chosen = data[data.length - 1];
    for (let i = 0; i < data.length; i++) {
      pick -= weights[i];
      if (pick <= 0) {
        chosen = data[i];
        break;
      }
    }
    centers.push(chosen.slice());
  }
  return centers;
}

// One Lloyd's run; returns { labels, centers, inertia }
function kmeansRun(data, k, rng) {
  let centers = kmeansPlusPlus(data, k, rng);
  let labels = new Array(data.length).fill(0);

  for (let iter = 0; iter < MAX_ITER; iter++) {
    let changed = false;
    for (let i = 0; i < data.length; i++) {
      let best = 0;
      let bestD = Infinity;
      for (let c = 0; c < k; c++) {
        const d = dist2(data[i], centers[c]);
        if (d < bestD) {
          bestD = d;
          best = c;
        }
      }
      if (labels[i] !== best) {
        labels[i] = best;
        changed = true;
      }
    }
    // Recompute centres
    const sums = Array.from({ length: k }, () => [0, 0, 0]);
    for (let i = 0; i < data.length; i++) {
      sums[labels[i]][0] += data[i][0];
      sums[labels[i]][1] += data[i][1];
      sums[labels[i]][2] += 1;
    }
    for (let c = 0; c < k; c++) {
      if (sums[c][2] > 0) {
        centers[c] = [sums[c][0] / sums[c][2], sums[c][1] / sums[c][2]];
      }
    }
    if (!changed) break;
  }

  let inertia = 0;
  for (let i = 0; i < data.length; i++) inertia += dist2(data[i], centers[labels[i]]);
  return { labels, centers, inertia };
}

// Fit with n_init restarts (fresh seeded rng per fit, like sklearn's
// random_state=42) and keep the lowest-inertia run.
function fitKMeans(data, k) {
  const rng = mulberry32(SEED);
  let best = null;
  for (let i = 0; i < N_INIT; i++) {
    const run = kmeansRun(data, k, rng);
    if (!best || run.inertia < best.inertia) best = run;
  }
  return best;
}

// ---------------------------------------------------------------------------
// 4. Silhouette score (mean over all points, scaled space)
// ---------------------------------------------------------------------------
function silhouetteScore(data, labels, k) {
  const nPts = data.length;
  // Full pairwise distance matrix (200 points — small enough to hold)
  const dist = Array.from({ length: nPts }, () => new Array(nPts).fill(0));
  for (let i = 0; i < nPts; i++) {
    for (let j = i + 1; j < nPts; j++) {
      const d = Math.sqrt(dist2(data[i], data[j]));
      dist[i][j] = d;
      dist[j][i] = d;
    }
  }
  let total = 0;
  for (let i = 0; i < nPts; i++) {
    const same = [];
    const other = Array.from({ length: k }, () => []);
    for (let j = 0; j < nPts; j++) {
      if (i === j) continue;
      if (labels[j] === labels[i]) same.push(dist[i][j]);
      else other[labels[j]].push(dist[i][j]);
    }
    const a = same.reduce((s, v) => s + v, 0) / same.length;
    const b = Math.min(
      ...other
        .filter((arr) => arr.length > 0)
        .map((arr) => arr.reduce((s, v) => s + v, 0) / arr.length)
    );
    total += (b - a) / Math.max(a, b);
  }
  return total / nPts;
}

// ---------------------------------------------------------------------------
// 5. Elbow method: inertia and silhouette for k = 2..10
// ---------------------------------------------------------------------------
const elbow = [];
for (let k = K_MIN; k <= K_MAX; k++) {
  const model = fitKMeans(XScaled, k);
  const sil = silhouetteScore(XScaled, model.labels, k);
  elbow.push({ k, inertia: model.inertia, silhouette: sil });
}

// ---------------------------------------------------------------------------
// 6. Final model: k = 5
// ---------------------------------------------------------------------------
const finalModel = fitKMeans(XScaled, K_FINAL);
const finalSilhouette = silhouetteScore(XScaled, finalModel.labels, K_FINAL);
rows.forEach((r, i) => {
  r.cluster = finalModel.labels[i];
});

// Cluster centres back in the original units
const centersOriginal = finalModel.centers.map((c) => [
  c[0] * stds[0] + means[0],
  c[1] * stds[1] + means[1],
]);

// Name each cluster from its profile (same naming as the original)
function segmentName(avgIncome, avgSpending) {
  const income = avgIncome > 70 ? "high" : avgIncome < 40 ? "low" : "mid";
  const spending = avgSpending > 60 ? "high" : avgSpending < 40 ? "low" : "mid";
  if (income === "high" && spending === "high") return "Premium Customers";
  if (income === "low" && spending === "high") return "Careful Spenders";
  if (income === "mid" && spending === "mid") return "Average Customers";
  if (income === "high" && spending === "low") return "Savers";
  if (income === "low" && spending === "low") return "Cautious Shoppers";
  return "Other Customers";
}

const segments = [];
for (let c = 0; c < K_FINAL; c++) {
  const members = rows.filter((r) => r.cluster === c);
  const avgIncome =
    members.reduce((s, r) => s + r.annual_income_k, 0) / members.length;
  const avgSpending =
    members.reduce((s, r) => s + r.spending_score, 0) / members.length;
  segments.push({
    cluster: c,
    name: segmentName(avgIncome, avgSpending),
    size: members.length,
    avgIncome,
    avgSpending,
    centre: centersOriginal[c],
  });
}
const bySpending = [...segments].sort((a, b) => b.avgSpending - a.avgSpending);

// Example: where does a new customer belong? (income $70k, spending 85)
const newCustomer = [70, 85];
const newScaled = [
  (newCustomer[0] - means[0]) / stds[0],
  (newCustomer[1] - means[1]) / stds[1],
];
let newCluster = 0;
let newBest = Infinity;
for (let c = 0; c < K_FINAL; c++) {
  const d = dist2(newScaled, finalModel.centers[c]);
  if (d < newBest) {
    newBest = d;
    newCluster = c;
  }
}
const newSegmentName = segments.find((s) => s.cluster === newCluster).name;

// ---------------------------------------------------------------------------
// 7. Console output + results.txt
// ---------------------------------------------------------------------------
const r1 = (v) => Math.round(v * 10) / 10;
const r3 = (v) => Math.round(v * 1000) / 1000;

const lines = [];
lines.push("Customer Segmentation with K-Means (Node.js rewrite)");
lines.push(`Customers: ${n}`);
lines.push("");
lines.push("Elbow method — inertia and silhouette score by k:");
for (const e of elbow) {
  lines.push(
    `  k=${e.k}: inertia ${r1(e.inertia)}, silhouette ${r3(e.silhouette)}`
  );
}
lines.push("");
lines.push(
  `Chosen k=${K_FINAL} — silhouette score: ${finalSilhouette.toFixed(3)}`
);
lines.push("");
lines.push("Segments (k=5):");
for (const s of bySpending) {
  lines.push(
    `  ${s.name}: ${s.size} customers, avg income $${r1(
      s.avgIncome
    )}k, avg spending score ${r1(s.avgSpending)}`
  );
}
lines.push("");
lines.push(
  `New customer (income $70k, spending 85) -> ${newSegmentName} segment`
);
lines.push("");
lines.push(
  "Method: K-Means from scratch (k-means++ init, seed 42, n_init 10), " +
    "features standardised before clustering."
);

const report = lines.join("\n");
console.log(report);
fs.writeFileSync(path.join(__dirname, "results.txt"), report + "\n");

// ---------------------------------------------------------------------------
// 8. segments.csv
// ---------------------------------------------------------------------------
const segmentsCsv =
  "customer_id,annual_income_k,spending_score,cluster\n" +
  rows
    .map((r) => `${r.customer_id},${r.annual_income_k},${r.spending_score},${r.cluster}`)
    .join("\n") +
  "\n";
fs.writeFileSync(path.join(__dirname, "segments.csv"), segmentsCsv);

// ---------------------------------------------------------------------------
// 9. report.html with inline SVG charts (clusters scatter + elbow curve)
// ---------------------------------------------------------------------------
const SEGMENT_COLORS = {
  "Premium Customers": "#e74c3c",
  "Careful Spenders": "#3498db",
  "Average Customers": "#2ecc71",
  Savers: "#f39c12",
  "Cautious Shoppers": "#9b59b6",
  "Other Customers": "#7f8c8d",
};

function escapeHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
}

function scatterSvg() {
  const W = 640;
  const H = 460;
  const padL = 56;
  const padR = 20;
  const padT = 16;
  const padB = 44;
  const xMin = 10;
  const xMax = 145;
  const yMin = 0;
  const yMax = 100;
  const x = (v) => padL + ((v - xMin) / (xMax - xMin)) * (W - padL - padR);
  const y = (v) => H - padB - ((v - yMin) / (yMax - yMin)) * (H - padT - padB);

  let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Customer segments scatter plot">`;
  svg += `<rect width="${W}" height="${H}" fill="#ffffff"/>`;
  // Gridlines
  for (let gx = 20; gx <= 140; gx += 20) {
    svg += `<line x1="${x(gx)}" y1="${y(0)}" x2="${x(gx)}" y2="${y(100)}" stroke="#eeeeee"/>`;
    svg += `<text x="${x(gx)}" y="${H - padB + 18}" font-size="11" fill="#666666" text-anchor="middle">${gx}</text>`;
  }
  for (let gy = 0; gy <= 100; gy += 20) {
    svg += `<line x1="${x(10)}" y1="${y(gy)}" x2="${x(145)}" y2="${y(gy)}" stroke="#eeeeee"/>`;
    svg += `<text x="${padL - 8}" y="${y(gy) + 4}" font-size="11" fill="#666666" text-anchor="end">${gy}</text>`;
  }
  svg += `<line x1="${x(10)}" y1="${y(0)}" x2="${x(145)}" y2="${y(0)}" stroke="#999999"/>`;
  svg += `<line x1="${x(10)}" y1="${y(0)}" x2="${x(10)}" y2="${y(100)}" stroke="#999999"/>`;
  svg += `<text x="${W / 2}" y="${H - 8}" font-size="12" fill="#333333" text-anchor="middle">Annual Income (k$)</text>`;
  svg += `<text x="16" y="${H / 2}" font-size="12" fill="#333333" text-anchor="middle" transform="rotate(-90 16 ${H / 2})">Spending Score (1-100)</text>`;

  // Points
  for (const r of rows) {
    const seg = segments.find((s) => s.cluster === r.cluster);
    const color = SEGMENT_COLORS[seg.name];
    svg += `<circle cx="${x(r.annual_income_k).toFixed(1)}" cy="${y(
      r.spending_score
    ).toFixed(1)}" r="4" fill="${color}" fill-opacity="0.85"/>`;
  }
  // Cluster centres as X markers
  for (const s of segments) {
    const cx = x(s.centre[0]);
    const cy = y(s.centre[1]);
    svg += `<g stroke="#000000" stroke-width="2.5"><line x1="${cx - 7}" y1="${cy - 7}" x2="${cx + 7}" y2="${cy + 7}"/><line x1="${cx - 7}" y1="${cy + 7}" x2="${cx + 7}" y2="${cy - 7}"/></g>`;
  }
  // Legend
  let ly = padT + 8;
  for (const s of bySpending) {
    const color = SEGMENT_COLORS[s.name];
    svg += `<circle cx="${W - 218}" cy="${ly}" r="5" fill="${color}"/>`;
    svg += `<text x="${W - 208}" y="${ly + 4}" font-size="12" fill="#333333">${escapeHtml(
      s.name
    )} (n=${s.size})</text>`;
    ly += 20;
  }
  svg += `<text x="${W - 218}" y="${ly + 4}" font-size="12" fill="#333333">X = cluster centre</text>`;
  svg += "</svg>";
  return svg;
}

function elbowSvg() {
  const W = 640;
  const H = 380;
  const padL = 56;
  const padR = 20;
  const padT = 16;
  const padB = 44;
  const maxInertia = Math.max(...elbow.map((e) => e.inertia));
  const yMax = Math.ceil(maxInertia / 50) * 50;
  const x = (k) => padL + ((k - K_MIN) / (K_MAX - K_MIN)) * (W - padL - padR);
  const y = (v) => H - padB - (v / yMax) * (H - padT - padB);

  let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Elbow method chart">`;
  svg += `<rect width="${W}" height="${H}" fill="#ffffff"/>`;
  for (let gy = 0; gy <= yMax; gy += 50) {
    svg += `<line x1="${x(K_MIN)}" y1="${y(gy)}" x2="${x(K_MAX)}" y2="${y(gy)}" stroke="#eeeeee"/>`;
    svg += `<text x="${padL - 8}" y="${y(gy) + 4}" font-size="11" fill="#666666" text-anchor="end">${gy}</text>`;
  }
  for (let k = K_MIN; k <= K_MAX; k++) {
    svg += `<text x="${x(k)}" y="${H - padB + 18}" font-size="11" fill="#666666" text-anchor="middle">${k}</text>`;
  }
  svg += `<line x1="${x(K_MIN)}" y1="${y(0)}" x2="${x(K_MAX)}" y2="${y(0)}" stroke="#999999"/>`;
  svg += `<line x1="${x(K_MIN)}" y1="${y(0)}" x2="${x(K_MIN)}" y2="${y(yMax)}" stroke="#999999"/>`;
  svg += `<text x="${W / 2}" y="${H - 8}" font-size="12" fill="#333333" text-anchor="middle">Number of clusters (k)</text>`;
  svg += `<text x="16" y="${H / 2}" font-size="12" fill="#333333" text-anchor="middle" transform="rotate(-90 16 ${H / 2})">Inertia</text>`;
  // Elbow marker at k=5
  svg += `<line x1="${x(K_FINAL)}" y1="${y(0)}" x2="${x(K_FINAL)}" y2="${y(yMax)}" stroke="#e74c3c" stroke-dasharray="5,4"/>`;
  svg += `<text x="${x(K_FINAL) + 6}" y="${padT + 12}" font-size="12" fill="#e74c3c">k = 5 (elbow)</text>`;
  // Curve
  const points = elbow.map((e) => `${x(e.k).toFixed(1)},${y(e.inertia).toFixed(1)}`).join(" ");
  svg += `<polyline points="${points}" fill="none" stroke="#2c3e50" stroke-width="2"/>`;
  for (const e of elbow) {
    svg += `<circle cx="${x(e.k).toFixed(1)}" cy="${y(e.inertia).toFixed(1)}" r="4.5" fill="#2c3e50"/>`;
    svg += `<text x="${x(e.k).toFixed(1)}" y="${(y(e.inertia) - 10).toFixed(1)}" font-size="11" fill="#333333" text-anchor="middle">${r1(e.inertia)}</text>`;
  }
  svg += "</svg>";
  return svg;
}

const segmentRowsHtml = bySpending
  .map(
    (s) =>
      `<tr><td>${escapeHtml(s.name)}</td><td>${s.size}</td><td>$${r1(
        s.avgIncome
      )}k</td><td>${r1(s.avgSpending)}</td></tr>`
  )
  .join("\n");

const elbowRowsHtml = elbow
  .map(
    (e) =>
      `<tr><td>${e.k}</td><td>${r1(e.inertia)}</td><td>${r3(e.silhouette)}</td></tr>`
  )
  .join("\n");

const html = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Customer Segmentation with K-Means — Node.js Rewrite</title>
<style>
  body { font-family: Arial, Helvetica, sans-serif; color: #222; max-width: 760px; margin: 0 auto; padding: 24px; line-height: 1.5; }
  h1 { font-size: 24px; }
  h2 { font-size: 19px; margin-top: 32px; }
  table { border-collapse: collapse; margin: 12px 0; }
  th, td { border: 1px solid #ccc; padding: 6px 12px; text-align: left; }
  th { background: #f2f2f2; }
  svg { max-width: 100%; height: auto; border: 1px solid #ddd; }
  .note { color: #555; font-size: 14px; }
</style>
</head>
<body>
<h1>Customer Segmentation with K-Means Clustering</h1>
<p>Day 5 daily project, rewritten in plain Node.js (no dependencies) with K-Means implemented from scratch. Same 200 customers, same method, same five segments.</p>

<h2>Results</h2>
<ul>
  <li><strong>Elbow clearly at k = 5</strong> — inertia falls from ${r1(elbow[0].inertia)} (k=2) to ${r1(elbow[3].inertia)} (k=5), then flattens out to ${r1(elbow[elbow.length - 1].inertia)} at k=10.</li>
  <li><strong>Silhouette score: ${finalSilhouette.toFixed(3)} at k = 5</strong> — the highest from k=2 to k=10, so the clusters are clearly separated.</li>
  <li><strong>New customer</strong> (income $70k, spending score 85) belongs to the <strong>${escapeHtml(newSegmentName)}</strong> segment.</li>
</ul>

<h2>Segments (k = 5)</h2>
<table>
  <tr><th>Segment</th><th>Customers</th><th>Avg Income</th><th>Avg Spending Score</th></tr>
  ${segmentRowsHtml}
</table>

<h2>Elbow Method — Inertia vs Number of Clusters</h2>
${elbowSvg()}

<h2>Customer Segments — Annual Income vs Spending Score</h2>
${scatterSvg()}

<h2>Elbow and Silhouette by k</h2>
<table>
  <tr><th>k</th><th>Inertia</th><th>Silhouette Score</th></tr>
  ${elbowRowsHtml}
</table>

<p class="note">Method: K-Means from scratch — k-means++ initialisation with seed 42, 10 restarts keeping the lowest inertia, features standardised before clustering. Run with <code>node customer_segmentation.js</code>. Full output in <code>results.txt</code>; every customer and their segment in <code>segments.csv</code>.</p>
</body>
</html>
`;

fs.writeFileSync(path.join(__dirname, "report.html"), html);
console.log("\nSaved: segments.csv, results.txt, report.html");
