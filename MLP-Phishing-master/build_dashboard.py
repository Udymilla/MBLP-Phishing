"""Gera dashboard.html com todos os dados e imagens embutidos (sem servidor)."""
import base64, json, csv, pathlib

ROOT = pathlib.Path(__file__).parent
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

# ── dados ──────────────────────────────────────────────────────────────────
with open(TABLES / "grid_results.csv") as f:
    reader = csv.DictReader(f)
    grid = list(reader)

with open(TABLES / "robustness_per_seed.csv") as f:
    reader = csv.DictReader(f)
    rob_seeds = list(reader)

with open(TABLES / "robustness_summary.json") as f:
    rob_summary = json.load(f)

with open(TABLES / "loss_curves_lite.json") as f:
    curves = json.load(f)

# ── imagens base64 ─────────────────────────────────────────────────────────
def b64(name):
    with open(FIGURES / f"{name}.png", "rb") as f:
        return base64.b64encode(f.read()).decode()

imgs = {k: b64(k) for k in
        ["loss_curves_all", "loss_curve_best", "parameter_effects", "confusion_matrix_best"]}

# ── helpers de formatação ──────────────────────────────────────────────────
best_id = rob_summary["config_id"]

def pct(v): return f"{float(v)*100:.2f}%"
def num(v, d=4): return f"{float(v):.{d}f}"

# cor por valor (verde=bom, vermelho=ruim)
def heat(v, lo=0.92, hi=0.962):
    v = float(v)
    t = min(1, max(0, (v - lo) / (hi - lo)))
    r = int(220 - t * 140)
    g = int(200 + t * 30)
    return f"rgb({r},{g},160)"

# ── tabela dos 27 experimentos ─────────────────────────────────────────────
def grid_rows():
    rows = ""
    sorted_grid = sorted(grid, key=lambda r: float(r["val_f1"]), reverse=True)
    for i, r in enumerate(sorted_grid):
        best = r["config_id"] == best_id
        rank = i + 1
        badge = ' <span class="badge">★ Melhor</span>' if best else ""
        rows += f"""
        <tr class="{'best-row' if best else ''}">
          <td>{rank}</td>
          <td><b>{r['config_id']}</b>{badge}</td>
          <td>{r['n_layers']}</td>
          <td>{r['neurons']}</td>
          <td>{r['learning_rate']}</td>
          <td>{r['n_iter']}</td>
          <td>{num(r['final_loss'])}</td>
          <td style="background:{heat(r['train_accuracy'])}">{pct(r['train_accuracy'])}</td>
          <td style="background:{heat(r['val_accuracy'])}">{pct(r['val_accuracy'])}</td>
          <td style="background:{heat(r['val_f1'])}">{pct(r['val_f1'])}</td>
        </tr>"""
    return rows

# ── tabela de robustez ─────────────────────────────────────────────────────
def rob_rows():
    rows = ""
    for r in rob_seeds:
        rows += f"""
        <tr>
          <td>{r['seed']}</td>
          <td>{pct(r['accuracy'])}</td>
          <td>{pct(r['precision'])}</td>
          <td>{pct(r['recall'])}</td>
          <td>{pct(r['f1'])}</td>
          <td>{r['n_iter']}</td>
        </tr>"""
    agg = rob_summary["aggregate"]
    rows += f"""
        <tr class="mean-row">
          <td><b>Média</b></td>
          <td><b>{pct(agg['accuracy']['mean'])}</b></td>
          <td><b>{pct(agg['precision']['mean'])}</b></td>
          <td><b>{pct(agg['recall']['mean'])}</b></td>
          <td><b>{pct(agg['f1']['mean'])}</b></td>
          <td>—</td>
        </tr>
        <tr class="std-row">
          <td>± Desv. pad.</td>
          <td>± {pct(agg['accuracy']['std'])}</td>
          <td>± {pct(agg['precision']['std'])}</td>
          <td>± {pct(agg['recall']['std'])}</td>
          <td>± {pct(agg['f1']['std'])}</td>
          <td>—</td>
        </tr>"""
    return rows

# ── dados JS ──────────────────────────────────────────────────────────────
agg = rob_summary["aggregate"]
cm = rob_summary["confusion_last"]
curves_js = json.dumps(curves)

METRIC_CARDS = [
    ("Acurácia", f"{agg['accuracy']['mean']*100:.2f}%", f"± {agg['accuracy']['std']*100:.2f}%", "#4c72b0"),
    ("Precisão", f"{agg['precision']['mean']*100:.2f}%", f"± {agg['precision']['std']*100:.2f}%", "#55a868"),
    ("Recall", f"{agg['recall']['mean']*100:.2f}%", f"± {agg['recall']['std']*100:.2f}%", "#c44e52"),
    ("F1-score", f"{agg['f1']['mean']*100:.2f}%", f"± {agg['f1']['std']*100:.2f}%", "#8172b2"),
]

def metric_cards():
    return "".join(f"""
    <div class="card" style="border-top:4px solid {color}">
      <div class="card-label">{label}</div>
      <div class="card-value">{val}</div>
      <div class="card-sub">{sub}</div>
    </div>""" for label, val, sub, color in METRIC_CARDS)

# ── datasets para os gráficos Chart.js ────────────────────────────────────
COLORS = {
    "0.001": "#e15759", "0.01": "#4e79a7", "0.1": "#59a14f"
}
STYLE = {1: "solid", 2: "dashed", 3: "dotted"}

def curve_datasets():
    ds = []
    for cid, pts in curves.items():
        parts = cid.split("_")  # L1 N16 LR0.001
        lr = parts[2].replace("LR", "")
        n_layers = int(parts[0][1:])
        neurons = int(parts[1][1:])
        ds.append(json.dumps({
            "label": cid,
            "data": pts,
            "borderColor": COLORS.get(lr, "#aaa"),
            "borderWidth": 1.5,
            "borderDash": [] if n_layers == 1 else ([6,3] if n_layers == 2 else [2,2]),
            "pointRadius": 0,
            "tension": 0.3,
        }))
    return "[" + ",".join(ds) + "]"

# ── efeito dos parâmetros (médias) ─────────────────────────────────────────
from collections import defaultdict

def param_means(param, values):
    grouped = defaultdict(list)
    for r in grid:
        grouped[r[param]].append(float(r["val_f1"]))
    means = [sum(grouped[str(v)])/len(grouped[str(v)]) for v in values]
    return means

layer_means = param_means("n_layers", [1, 2, 3])
neuron_means = param_means("neurons", [16, 32, 64])
lr_means = param_means("learning_rate", [0.001, 0.01, 0.1])

# ── HTML ──────────────────────────────────────────────────────────────────
HTML = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dashboard MLP — Phishing Websites</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4/dist/chart.umd.min.js"></script>
<style>
  :root {{
    --bg: #f4f6fb; --panel: #fff; --accent: #4c72b0;
    --text: #1a1a2e; --sub: #666; --border: #e0e4ef;
    --best: #e8f4e8; --best-b: #55a868;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Segoe UI', Arial, sans-serif; background: var(--bg); color: var(--text); }}

  /* NAV */
  nav {{ position: fixed; top: 0; left: 0; width: 210px; height: 100vh;
         background: var(--accent); color: #fff; padding: 24px 16px; z-index: 100; }}
  nav h2 {{ font-size: 15px; font-weight: 700; margin-bottom: 8px; opacity:.9; }}
  nav p {{ font-size: 11px; opacity:.7; margin-bottom: 24px; line-height:1.5; }}
  nav a {{ display: block; padding: 10px 12px; border-radius: 8px; color: #fff;
           text-decoration: none; font-size: 13px; margin-bottom: 4px; transition:.15s; }}
  nav a:hover, nav a.active {{ background: rgba(255,255,255,.18); }}
  nav .divider {{ height: 1px; background: rgba(255,255,255,.2); margin: 12px 0; }}

  /* MAIN */
  main {{ margin-left: 210px; padding: 32px 36px; }}
  .section {{ margin-bottom: 52px; scroll-margin-top: 24px; }}
  h1 {{ font-size: 26px; font-weight: 700; color: var(--accent); margin-bottom: 4px; }}
  h3 {{ font-size: 16px; font-weight: 600; color: var(--accent); margin-bottom: 14px; }}
  .subtitle {{ color: var(--sub); font-size: 13px; margin-bottom: 28px; }}

  /* CARDS */
  .cards {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 32px; }}
  .card {{ background: var(--panel); border-radius: 12px; padding: 20px 22px;
           box-shadow: 0 1px 6px rgba(0,0,0,.07); }}
  .card-label {{ font-size: 12px; color: var(--sub); text-transform: uppercase;
                 letter-spacing: .06em; margin-bottom: 8px; }}
  .card-value {{ font-size: 28px; font-weight: 700; color: var(--text); }}
  .card-sub {{ font-size: 12px; color: var(--sub); margin-top: 4px; }}

  /* INFO STRIP */
  .info-strip {{ display: flex; gap: 24px; flex-wrap: wrap; margin-bottom: 28px; }}
  .info-chip {{ background: var(--panel); border-radius: 8px; padding: 10px 16px;
                border: 1px solid var(--border); font-size: 13px; }}
  .info-chip b {{ color: var(--accent); }}

  /* TABLE */
  .tbl-wrap {{ overflow-x: auto; border-radius: 10px;
               box-shadow: 0 1px 6px rgba(0,0,0,.07); }}
  table {{ width: 100%; border-collapse: collapse; background: var(--panel); font-size: 13px; }}
  th {{ background: var(--accent); color: #fff; padding: 11px 12px; text-align: left;
        font-weight: 600; cursor: pointer; user-select: none; white-space: nowrap; }}
  th:hover {{ background: #3a5f9a; }}
  td {{ padding: 9px 12px; border-bottom: 1px solid var(--border); }}
  tr:last-child td {{ border-bottom: none; }}
  tr:hover td {{ background: #f0f4ff; }}
  .best-row td {{ background: var(--best) !important; }}
  .mean-row td {{ background: #eef4ff; font-weight: 600; }}
  .std-row td {{ background: #f7f9ff; font-size: 12px; color: var(--sub); }}
  .badge {{ background: var(--best-b); color: #fff; font-size: 11px; padding: 2px 7px;
            border-radius: 99px; margin-left: 6px; font-weight: 600; }}

  /* CHARTS */
  .chart-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
  .chart-box {{ background: var(--panel); border-radius: 12px; padding: 20px;
                box-shadow: 0 1px 6px rgba(0,0,0,.07); }}
  .chart-box.full {{ grid-column: 1 / -1; }}
  .chart-box canvas {{ max-height: 340px; }}

  /* CONFUSION */
  .cm-grid {{ display: grid; grid-template-columns: auto 1fr 1fr; gap: 2px;
              font-size: 14px; width: fit-content; }}
  .cm-cell {{ padding: 20px 28px; text-align: center; border-radius: 6px; }}
  .cm-header {{ font-weight: 600; font-size: 12px; color: var(--sub);
                display: flex; align-items: center; justify-content: center; }}
  .cm-TP {{ background: #d4edda; color: #155724; }}
  .cm-TN {{ background: #d4edda; color: #155724; }}
  .cm-FP {{ background: #f8d7da; color: #721c24; }}
  .cm-FN {{ background: #f8d7da; color: #721c24; }}
  .cm-num {{ font-size: 28px; font-weight: 700; display: block; }}
  .cm-lbl {{ font-size: 11px; opacity: .8; }}

  /* FIGURES */
  .fig-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
  .fig-box {{ background: var(--panel); border-radius: 12px; padding: 16px;
              box-shadow: 0 1px 6px rgba(0,0,0,.07); text-align: center; }}
  .fig-box img {{ width: 100%; border-radius: 6px; }}
  .fig-box p {{ font-size: 12px; color: var(--sub); margin-top: 8px; }}

  /* LEGEND */
  .legend {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; font-size: 12px; }}
  .legend-item {{ display: flex; align-items: center; gap: 5px; }}
  .leg-line {{ width: 24px; height: 3px; border-radius: 2px; }}
</style>
</head>
<body>

<nav>
  <h2>MLP Phishing</h2>
  <p>UCI Dataset #327<br>scikit-learn · SGD</p>
  <a href="#resumo" class="active">Resumo</a>
  <a href="#grade">Busca em Grade</a>
  <a href="#curvas">Curvas de Perda</a>
  <a href="#parametros">Efeito dos Parâmetros</a>
  <a href="#robustez">Robustez</a>
  <a href="#figuras">Figuras</a>
</nav>

<main>

<!-- HEADER -->
<div class="section" id="resumo">
  <h1>Dashboard — MLP Phishing Websites</h1>
  <p class="subtitle">UCI Dataset #327 · 11.055 instâncias · 30 atributos · Classificação binária</p>

  <div class="info-strip">
    <div class="info-chip">Melhor config: <b>{best_id}</b></div>
    <div class="info-chip">Parâmetros variados: <b>Camadas · Neurônios · Taxa de aprendizado</b></div>
    <div class="info-chip">Solver: <b>SGD</b> · Momentum: <b>0.9</b> · max_iter: <b>500</b></div>
    <div class="info-chip">Divisão: <b>60% treino / 20% val / 20% teste</b></div>
  </div>

  <h3>Métricas finais (conjunto de teste · média de 5 sementes)</h3>
  <div class="cards">
{metric_cards()}
  </div>
</div>

<!-- GRADE -->
<div class="section" id="grade">
  <h3>Busca em Grade — 27 Experimentos (ordenado por F1 val.)</h3>
  <div class="tbl-wrap">
    <table id="gridTable">
      <thead>
        <tr>
          <th onclick="sortTable('gridTable',0)"># ↕</th>
          <th onclick="sortTable('gridTable',1)">Configuração ↕</th>
          <th onclick="sortTable('gridTable',2)">Camadas ↕</th>
          <th onclick="sortTable('gridTable',3)">Neurônios ↕</th>
          <th onclick="sortTable('gridTable',4)">Taxa aprendizado ↕</th>
          <th onclick="sortTable('gridTable',5)">Iterações ↕</th>
          <th onclick="sortTable('gridTable',6)">Perda final ↕</th>
          <th onclick="sortTable('gridTable',7)">Acc. treino ↕</th>
          <th onclick="sortTable('gridTable',8)">Acc. val. ↕</th>
          <th onclick="sortTable('gridTable',9)">F1 val. ↕</th>
        </tr>
      </thead>
      <tbody>
{grid_rows()}
      </tbody>
    </table>
  </div>
</div>

<!-- CURVAS -->
<div class="section" id="curvas">
  <h3>Curvas de Convergência (Perda × Iterações)</h3>
  <div class="legend">
    <span style="font-weight:600;margin-right:4px">Cor = taxa de aprendizado:</span>
    <span class="legend-item"><span class="leg-line" style="background:#e15759"></span> lr = 0.001</span>
    <span class="legend-item"><span class="leg-line" style="background:#4e79a7"></span> lr = 0.01</span>
    <span class="legend-item"><span class="leg-line" style="background:#59a14f"></span> lr = 0.1</span>
    <span style="margin-left:12px;font-weight:600">Traço = nº de camadas:</span>
    <span class="legend-item"><span class="leg-line" style="background:#888"></span> 1 camada</span>
    <span class="legend-item"><span class="leg-line" style="background:#888;border-top:3px dashed #888;height:0"></span> 2 camadas (tracejado)</span>
    <span class="legend-item"><span class="leg-line" style="background:#888;border-top:3px dotted #888;height:0"></span> 3 camadas (pontilhado)</span>
  </div>
  <div class="chart-grid">
    <div class="chart-box full"><canvas id="curvasChart"></canvas></div>
  </div>
</div>

<!-- PARÂMETROS -->
<div class="section" id="parametros">
  <h3>Efeito Marginal de Cada Parâmetro (F1 médio na validação)</h3>
  <div class="chart-grid">
    <div class="chart-box"><canvas id="chartLayers"></canvas></div>
    <div class="chart-box"><canvas id="chartNeurons"></canvas></div>
    <div class="chart-box full"><canvas id="chartLR"></canvas></div>
  </div>
</div>

<!-- ROBUSTEZ -->
<div class="section" id="robustez">
  <h3>Teste de Robustez — {best_id} · 5 sementes · conjunto de teste</h3>
  <div class="chart-grid">
    <div>
      <div class="tbl-wrap" style="margin-bottom:24px">
        <table>
          <thead><tr>
            <th>Semente</th><th>Acurácia</th><th>Precisão</th><th>Recall</th><th>F1</th><th>Iterações</th>
          </tr></thead>
          <tbody>{rob_rows()}</tbody>
        </table>
      </div>
    </div>
    <div class="chart-box" style="align-self:start">
      <p style="font-weight:600;margin-bottom:16px;font-size:13px">Matriz de Confusão (última semente)</p>
      <div style="margin-bottom:12px;font-size:12px;color:var(--sub)">
        Classe positiva = <b>phishing</b>
      </div>
      <div style="display:grid;grid-template-columns:80px 1fr 1fr;gap:6px;font-size:13px">
        <div></div>
        <div style="text-align:center;font-weight:600;padding:6px;font-size:12px;color:var(--sub)">Predito: Legítimo</div>
        <div style="text-align:center;font-weight:600;padding:6px;font-size:12px;color:var(--sub)">Predito: Phishing</div>
        <div style="font-weight:600;font-size:12px;color:var(--sub);display:flex;align-items:center">Real: Legítimo</div>
        <div class="cm-cell cm-TN"><span class="cm-num">{cm[0][0]}</span><span class="cm-lbl">Verdadeiro Negativo</span></div>
        <div class="cm-cell cm-FP"><span class="cm-num">{cm[0][1]}</span><span class="cm-lbl">Falso Positivo</span></div>
        <div style="font-weight:600;font-size:12px;color:var(--sub);display:flex;align-items:center">Real: Phishing</div>
        <div class="cm-cell cm-FN"><span class="cm-num">{cm[1][0]}</span><span class="cm-lbl">Falso Negativo</span></div>
        <div class="cm-cell cm-TP"><span class="cm-num">{cm[1][1]}</span><span class="cm-lbl">Verdadeiro Positivo</span></div>
      </div>
    </div>
  </div>
</div>

<!-- FIGURAS -->
<div class="section" id="figuras">
  <h3>Figuras Geradas pelo Pipeline</h3>
  <div class="fig-grid">
    <div class="fig-box">
      <img src="data:image/png;base64,{imgs['loss_curves_all']}" alt="Curvas de perda — 27 experimentos">
      <p>Curvas de convergência — 27 experimentos</p>
    </div>
    <div class="fig-box">
      <img src="data:image/png;base64,{imgs['loss_curve_best']}" alt="Melhor configuração">
      <p>Curva de perda — melhor configuração ({best_id})</p>
    </div>
    <div class="fig-box">
      <img src="data:image/png;base64,{imgs['parameter_effects']}" alt="Efeito dos parâmetros">
      <p>Efeito marginal dos hiperparâmetros</p>
    </div>
    <div class="fig-box">
      <img src="data:image/png;base64,{imgs['confusion_matrix_best']}" alt="Matriz de confusão">
      <p>Matriz de confusão — conjunto de teste</p>
    </div>
  </div>
</div>

</main>

<script>
// ── dados embutidos ─────────────────────────────────────────────────────
const CURVES = {curves_js};
const LAYER_MEANS  = {json.dumps(layer_means)};
const NEURON_MEANS = {json.dumps(neuron_means)};
const LR_MEANS     = {json.dumps(lr_means)};

// ── curvas de perda ─────────────────────────────────────────────────────
const COLORS = {{"0.001":"#e15759","0.01":"#4e79a7","0.1":"#59a14f"}};
const DASHES = {{"1":[],"2":[6,3],"3":[2,2]}};

const curveDatasets = Object.entries(CURVES).map(([cid, pts]) => {{
  const parts = cid.split("_");
  const lr    = parts[2].replace("LR","");
  const layer = parts[0][1];
  return {{
    label: cid,
    data: pts.map((y,i) => ({{x:i+1, y}})),
    borderColor: COLORS[lr] || "#aaa",
    borderWidth: 1.5,
    borderDash: DASHES[layer] || [],
    pointRadius: 0,
    tension: 0.3,
  }};
}});

new Chart(document.getElementById("curvasChart"), {{
  type: "line",
  data: {{ datasets: curveDatasets }},
  options: {{
    responsive: true,
    parsing: false,
    animation: false,
    plugins: {{
      legend: {{ display: false }},
      tooltip: {{ mode: "nearest", intersect: false,
        callbacks: {{ label: ctx => `${{ctx.dataset.label}}: ${{ctx.parsed.y.toFixed(4)}}` }} }}
    }},
    scales: {{
      x: {{ type:"linear", title:{{display:true, text:"Iteração (época)"}}, ticks:{{maxTicksLimit:10}} }},
      y: {{ title:{{display:true, text:"Perda (log-loss)"}}, min:0 }}
    }}
  }}
}});

// ── efeito dos parâmetros ───────────────────────────────────────────────
function barChart(id, labels, data, title, color) {{
  new Chart(document.getElementById(id), {{
    type: "bar",
    data: {{
      labels,
      datasets: [{{ data, backgroundColor: color + "cc", borderColor: color, borderWidth: 1.5 }}]
    }},
    options: {{
      plugins: {{ legend:{{display:false}}, title:{{display:true, text:title, font:{{size:13}}}} }},
      scales: {{
        y: {{
          min: Math.min(...data) - 0.01,
          max: Math.max(...data) + 0.005,
          ticks: {{ callback: v => (v*100).toFixed(1) + "%" }}
        }}
      }}
    }}
  }});
}}

barChart("chartLayers",  ["1 camada","2 camadas","3 camadas"], LAYER_MEANS,  "F1 médio × Nº de camadas",  "#4c72b0");
barChart("chartNeurons", ["16","32","64"],                     NEURON_MEANS, "F1 médio × Neurônios/camada","#8172b2");
barChart("chartLR",      ["0.001","0.01","0.1"],               LR_MEANS,     "F1 médio × Taxa de aprendizado","#c44e52");

// ── ordenação da tabela ─────────────────────────────────────────────────
let sortDir = {{}};
function sortTable(id, col) {{
  const tbl = document.getElementById(id);
  const rows = Array.from(tbl.tBodies[0].rows);
  sortDir[col] = !sortDir[col];
  rows.sort((a, b) => {{
    const va = a.cells[col].innerText.replace("%","").replace("★ Melhor","").trim();
    const vb = b.cells[col].innerText.replace("%","").replace("★ Melhor","").trim();
    const na = parseFloat(va), nb = parseFloat(vb);
    const cmp = isNaN(na) ? va.localeCompare(vb) : na - nb;
    return sortDir[col] ? cmp : -cmp;
  }});
  rows.forEach(r => tbl.tBodies[0].appendChild(r));
}}

// ── nav ativo no scroll ─────────────────────────────────────────────────
const sections = document.querySelectorAll(".section");
const navLinks = document.querySelectorAll("nav a");
window.addEventListener("scroll", () => {{
  let cur = "";
  sections.forEach(s => {{ if (window.scrollY >= s.offsetTop - 80) cur = s.id; }});
  navLinks.forEach(a => a.classList.toggle("active", a.getAttribute("href") === "#" + cur));
}}, {{passive: true}});
</script>
</body>
</html>"""

out = ROOT / "dashboard.html"
out.write_text(HTML, encoding="utf-8")
print(f"Gerado: {out}  ({out.stat().st_size // 1024} KB)")
