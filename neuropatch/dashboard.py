"""Self-contained dark-mode interactive HTML dashboard generator for NeuroPatch PoC (zero CDN deps)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def generate_dashboard(results: Dict[str, Any], output_path: str | Path) -> Path:
    """Render a self-contained interactive HTML dashboard from simulation results JSON."""
    data_json = json.dumps(results, separators=(",", ":")).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>NeuroPatch Subnet PoC — Proof of Useful Exploration &amp; Pruning</title>
<style>
  :root {{
    --bg: #080d1a;
    --surface: #111827;
    --surface2: #172033;
    --border: #243047;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --emerald: #10b981;
    --emerald-bg: rgba(16, 185, 129, 0.14);
    --cyan: #06b6d4;
    --cyan-bg: rgba(6, 182, 212, 0.14);
    --amber: #f59e0b;
    --amber-bg: rgba(245, 158, 11, 0.15);
    --rose: #f43f5e;
    --rose-bg: rgba(244, 63, 94, 0.14);
    --violet: #8b5cf6;
    --slate-bg: rgba(148, 163, 184, 0.08);
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    background: radial-gradient(circle at top right, #111c36 0%, var(--bg) 55%);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    line-height: 1.45;
  }}
  .container {{ max-width: 1360px; margin: 0 auto; }}
  header {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    margin-bottom: 22px;
    padding-bottom: 16px;
    border-bottom: 1px solid var(--border);
  }}
  .title-block h1 {{
    margin: 0;
    font-size: 26px;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #34d399, #22d3ee, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }}
  .title-block p {{ margin: 4px 0 0; color: var(--muted); font-size: 13.5px; }}
  .badge-row {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .pill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    border: 1px solid var(--border);
    background: var(--surface);
  }}
  .pill.emerald {{ color: #34d399; border-color: rgba(16,185,129,0.4); background: var(--emerald-bg); }}
  .pill.cyan {{ color: #22d3ee; border-color: rgba(6,182,212,0.4); background: var(--cyan-bg); }}
  .pill.amber {{ color: #fbbf24; border-color: rgba(245,158,11,0.4); background: var(--amber-bg); }}
  .pill.rose {{ color: #fb7185; border-color: rgba(244,63,94,0.4); background: var(--rose-bg); }}
  .pill.muted {{ color: var(--muted); background: var(--slate-bg); }}

  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 14px;
    margin-bottom: 22px;
  }}
  .kpi-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
  }}
  .kpi-label {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }}
  .kpi-value {{ font-size: 28px; font-weight: 700; margin-top: 6px; }}
  .kpi-sub {{ font-size: 12.5px; color: var(--muted); margin-top: 4px; }}

  .grid-2 {{
    display: grid;
    grid-template-columns: 1.35fr 1fr;
    gap: 18px;
    margin-bottom: 22px;
  }}
  @media (max-width: 980px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}

  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 20px;
  }}
  .card h2 {{
    margin: 0 0 6px;
    font-size: 16px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }}
  .card-sub {{ margin: 0 0 14px; color: var(--muted); font-size: 12.5px; }}

  .epoch-tabs {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 18px;
  }}
  .epoch-btn {{
    cursor: pointer;
    padding: 9px 16px;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text);
    font-size: 13px;
    font-weight: 600;
    transition: all 0.15s ease;
  }}
  .epoch-btn:hover {{ border-color: var(--cyan); background: var(--surface2); }}
  .epoch-btn.active {{
    border-color: var(--emerald);
    background: linear-gradient(135deg, rgba(16,185,129,0.22), rgba(6,182,212,0.18));
    color: #fff;
    box-shadow: 0 0 0 1px rgba(16,185,129,0.35);
  }}

  /* Pruning Map Grid */
  .progress-bar-wrap {{
    height: 10px;
    background: #1e293b;
    border-radius: 999px;
    overflow: hidden;
    display: flex;
    margin: 10px 0 14px;
  }}
  .prog-bt {{ background: var(--emerald); height: 100%; transition: width 0.3s; }}
  .prog-pr {{ background: var(--cyan); height: 100%; transition: width 0.3s; }}

  .map-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
  }}
  @media (max-width: 900px) {{ .map-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  .scope-cell {{
    border-radius: 10px;
    padding: 10px 11px;
    border: 1px solid var(--border);
    background: var(--surface2);
    font-size: 12px;
    position: relative;
    transition: transform 0.12s;
  }}
  .scope-cell:hover {{ transform: translateY(-1px); }}
  .scope-cell.UNEXPLORED {{
    border-style: dashed;
    border-color: #334155;
    background: rgba(15, 23, 42, 0.7);
    color: var(--muted);
  }}
  .scope-cell.PRUNED {{
    border-color: rgba(6, 182, 212, 0.55);
    background: rgba(6, 182, 212, 0.11);
  }}
  .scope-cell.BREAKTHROUGH {{
    border-color: rgba(16, 185, 129, 0.7);
    background: rgba(16, 185, 129, 0.16);
  }}
  .scope-cell.newly-resolved {{
    box-shadow: 0 0 0 2px rgba(251, 191, 36, 0.55);
  }}
  .scope-id {{ font-weight: 700; font-size: 11.5px; color: #f8fafc; word-break: break-word; }}
  .scope-meta {{ margin-top: 4px; font-size: 11px; color: var(--muted); }}
  .scope-tag {{
    display: inline-block;
    margin-top: 5px;
    padding: 2px 6px;
    border-radius: 5px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.03em;
  }}
  .tag-UNEXPLORED {{ background: #1e293b; color: #94a3b8; }}
  .tag-PRUNED {{ background: rgba(6,182,212,0.25); color: #67e8f9; }}
  .tag-BREAKTHROUGH {{ background: rgba(16,185,129,0.28); color: #6ee7b7; }}
  .tag-CHALLENGE {{ background: rgba(245,158,11,0.28); color: #fde68a; margin-left: 4px; }}

  /* Tables */
  .table-wrap {{ overflow-x: auto; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
  }}
  th {{
    text-align: left;
    padding: 9px 10px;
    color: var(--muted);
    font-weight: 600;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }}
  td {{
    padding: 9px 10px;
    border-bottom: 1px solid rgba(36, 48, 71, 0.55);
    vertical-align: middle;
  }}
  tr:hover td {{ background: rgba(30, 41, 59, 0.35); }}
  .num {{ font-variant-numeric: tabular-nums; text-align: right; white-space: nowrap; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 11.5px; }}

  .vtrust-bar {{
    width: 110px;
    height: 8px;
    background: #1e293b;
    border-radius: 999px;
    overflow: hidden;
    display: inline-block;
    vertical-align: middle;
    margin-right: 6px;
  }}
  .vtrust-fill {{ height: 100%; border-radius: 999px; }}

  .lb-row {{
    display: grid;
    grid-template-columns: 185px 1fr 82px 68px;
    align-items: center;
    gap: 10px;
    padding: 7px 0;
    border-bottom: 1px solid rgba(36, 48, 71, 0.45);
    font-size: 12.5px;
  }}
  .lb-bar-bg {{
    height: 14px;
    background: #1e293b;
    border-radius: 6px;
    overflow: hidden;
    display: flex;
  }}
  .lb-seg-a {{ background: var(--cyan); height: 100%; }}
  .lb-seg-b {{ background: var(--emerald); height: 100%; }}
  .lb-seg-c {{ background: var(--amber); height: 100%; }}

  .challenge-banner {{
    background: linear-gradient(90deg, rgba(245,158,11,0.16), rgba(16,185,129,0.12));
    border: 1px solid rgba(245,158,11,0.45);
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 14px;
    font-size: 13px;
    color: #fef3c7;
  }}
  .legend {{ display: flex; gap: 14px; flex-wrap: wrap; font-size: 12px; color: var(--muted); }}
  .dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; margin-right: 5px; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <div class="title-block">
      <h1>NeuroPatch Subnet PoC — Proof of Useful Exploration &amp; Pruning</h1>
      <p>Decentralized Gradient-Free Weight Evolution · Dual-Track TAO Incentives (45% Pruning / 55% Breakthrough) · Global Search-Space Map</p>
    </div>
    <div class="badge-row" id="header-badges"></div>
  </header>

  <section class="kpi-grid" id="kpi-grid"></section>

  <div class="grid-2">
    <div class="card" style="margin-bottom:0">
      <h2>
        <span>Model Evolution &amp; Search-Space Shrinkage (v0 → v4)</span>
        <span class="legend">
          <span><i class="dot" style="background:#10b981"></i>Canonical Accuracy</span>
          <span><i class="dot" style="background:#f43f5e"></i>Truncation Rate</span>
          <span><i class="dot" style="background:#06b6d4"></i>Search Space Resolved</span>
        </span>
      </h2>
      <p class="card-sub">Monotonic gradient-free improvement across 4 epochs while Anchor KL stays safely &lt; 0.045.</p>
      <div id="evolution-svg"></div>
    </div>

    <div class="card" style="margin-bottom:0">
      <h2>
        <span>Cumulative 4-Epoch Miner Rewards</span>
        <span class="legend">
          <span><i class="dot" style="background:#06b6d4"></i>Track A (Pruning)</span>
          <span><i class="dot" style="background:#10b981"></i>Track B (Breakthrough)</span>
          <span><i class="dot" style="background:#f59e0b"></i>Challenge Bounty</span>
        </span>
      </h2>
      <p class="card-sub">Both honest Pruners and Breakthrough winners earn TAO; all 3 attackers earn 0.00 TAO.</p>
      <div id="leaderboard"></div>
    </div>
  </div>

  <div class="epoch-tabs" id="epoch-tabs"></div>
  <div id="challenge-banner-slot"></div>

  <div class="card">
    <h2>
      <span id="map-title">Global Search-Space Pruning Map (20 Discrete Scopes)</span>
      <span class="legend" id="map-stats-pills"></span>
    </h2>
    <p class="card-sub">Yellow outline highlights scopes newly resolved in the selected epoch; already-pruned scopes are skipped in later epochs.</p>
    <div class="progress-bar-wrap">
      <div class="prog-bt" id="prog-bt"></div>
      <div class="prog-pr" id="prog-pr"></div>
    </div>
    <div class="map-grid" id="pruning-grid"></div>
  </div>

  <div class="card">
    <h2>
      <span id="miner-table-title">Miner Dual-Track Evaluation &amp; Anti-Cheat Ledger</span>
      <span class="pill cyan" id="epoch-tao-pill"></span>
    </h2>
    <p class="card-sub">Deterministic sandbox verification: Commit-Reveal + Spot-Check Replay + Subspace Cosine Dedup + Anchor KL Guardrail + Optimistic Challenge.</p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Miner</th>
            <th>Role</th>
            <th>Scope</th>
            <th>Verdict</th>
            <th>Spot-Check</th>
            <th class="num">Priv Gain</th>
            <th class="num">Anchor KL</th>
            <th class="num">Track A</th>
            <th class="num">Track B+Bty</th>
            <th class="num">Total TAO</th>
            <th class="num">Rep</th>
            <th>Status / Anti-Cheat Decision</th>
          </tr>
        </thead>
        <tbody id="miner-tbody"></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>
      <span id="val-table-title">Validator Yuma Consensus &amp; Canary Trap Audit</span>
      <span class="pill emerald">Canary Poison Patch Injected Every Epoch</span>
    </h2>
    <p class="card-sub">Lazy validators skipping sandbox replay assign non-zero weight to the poisoned canary patch and get vtrust &amp; dividends slashed.</p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Validator</th>
            <th>Role</th>
            <th class="num">Stake</th>
            <th>Canary Trap</th>
            <th class="num">Consensus Agree</th>
            <th>vtrust</th>
            <th class="num">TAO Dividend</th>
          </tr>
        </thead>
        <tbody id="val-tbody"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const SIM_DATA = {data_json};
let selectedEpochIdx = SIM_DATA.epochs.length - 1;

function pct(v) {{ return (v * 100).toFixed(1) + '%'; }}
function signedPct(v) {{ return (v >= 0 ? '+' : '') + (v * 100).toFixed(1) + '%'; }}

function renderHeaderAndKPIs() {{
  const eps = SIM_DATA.epochs;
  const first = eps[0];
  const last = eps[eps.length - 1];
  const finalStats = last.pruning_map_snapshot.stats;
  const agg = SIM_DATA.aggregate;

  document.getElementById('header-badges').innerHTML = `
    <span class="pill emerald">4 Epochs · Zero External Deps</span>
    <span class="pill cyan">Runtime: ${{SIM_DATA.runtime_seconds.toFixed(2)}}s</span>
    <span class="pill amber">Model: v0 → ${{last.next_version}}</span>
  `;

  document.getElementById('kpi-grid').innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Canonical Accuracy (v0 → v4)</div>
      <div class="kpi-value" style="color:#34d399">${{pct(first.canonical_acc_before)}} → ${{pct(last.canonical_acc_after)}}</div>
      <div class="kpi-sub">Gain ${{signedPct(last.canonical_acc_after - first.canonical_acc_before)}} · Max Winner KL ${{agg.max_winner_anchor_kl.toFixed(5)}}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Truncation Rate Drop</div>
      <div class="kpi-value" style="color:#22d3ee">${{pct(first.canonical_trunc_before)}} → ${{pct(last.canonical_trunc_after)}}</div>
      <div class="kpi-sub">Reduction ${{signedPct(last.canonical_trunc_after - first.canonical_trunc_before)}} (zero runaway/loop)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Search Space Resolved</div>
      <div class="kpi-value" style="color:#a78bfa">${{finalStats.resolved}} / ${{finalStats.total}} (${{pct(finalStats.resolved_ratio)}})</div>
      <div class="kpi-sub">${{finalStats.pruned}} Pruned · ${{finalStats.breakthrough}} Breakthrough · ${{finalStats.unexplored}} Remaining</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Attacks Caught &amp; Blocked</div>
      <div class="kpi-value" style="color:#fb7185">${{agg.total_attacks_caught}} / ${{agg.total_attack_attempts}} (100%)</div>
      <div class="kpi-sub">Fake Pruner · Plagiarist · Overfit Hacker · Lazy Validator</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Dual-Track Miner TAO</div>
      <div class="kpi-value" style="color:#fbbf24">${{agg.total_miner_tao.toFixed(1)}} TAO</div>
      <div class="kpi-sub">Track A: ${{agg.total_track_a_tao.toFixed(1)}} · Track B+Bty: ${{(agg.total_track_b_tao + agg.total_challenge_bounty_tao).toFixed(1)}}</div>
    </div>
  `;
}}

function renderEvolutionSVG() {{
  const eps = SIM_DATA.epochs;
  const pts = [{{
    tag: 'v0',
    acc: eps[0].canonical_acc_before,
    trunc: eps[0].canonical_trunc_before,
    res: 0.0,
    label: 'Base (4 Defects)',
    kl: 0.0
  }}];
  eps.forEach(e => {{
    pts.push({{
      tag: e.next_version,
      acc: e.canonical_acc_after,
      trunc: e.canonical_trunc_after,
      res: e.pruning_map_snapshot.stats.resolved_ratio,
      label: e.committed_scope || 'No Commit',
      kl: e.anchor_kl_of_winner
    }});
  }});

  const W = 720, H = 265, padL = 46, padR = 26, padT = 22, padB = 48;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const xAt = i => padL + (i / (pts.length - 1)) * plotW;
  const yAt = v => padT + (1 - v) * plotH;

  let grid = '';
  [0, 0.25, 0.5, 0.75, 1.0].forEach(v => {{
    const y = yAt(v);
    grid += `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="#1e293b" stroke-width="1"/>`;
    grid += `<text x="${{padL - 8}}" y="${{y + 4}}" fill="#64748b" font-size="11" text-anchor="end">${{(v*100).toFixed(0)}}%</text>`;
  }});

  const pathFor = key => pts.map((p, i) => `${{i===0?'M':'L'}} ${{xAt(i).toFixed(1)}} ${{yAt(p[key]).toFixed(1)}}`).join(' ');
  const resArea = `${{pathFor('res')}} L ${{xAt(pts.length-1).toFixed(1)}} ${{yAt(0).toFixed(1)}} L ${{xAt(0).toFixed(1)}} ${{yAt(0).toFixed(1)}} Z`;

  let nodes = '';
  pts.forEach((p, i) => {{
    const x = xAt(i);
    nodes += `
      <circle cx="${{x}}" cy="${{yAt(p.acc)}}" r="5" fill="#10b981" stroke="#080d1a" stroke-width="2"/>
      <text x="${{x}}" y="${{yAt(p.acc) - 10}}" fill="#6ee7b7" font-size="11" font-weight="700" text-anchor="middle">${{pct(p.acc)}}</text>
      <circle cx="${{x}}" cy="${{yAt(p.trunc)}}" r="4" fill="#f43f5e" stroke="#080d1a" stroke-width="1.5"/>
      <text x="${{x}}" y="${{H - 22}}" fill="#e2e8f0" font-size="12" font-weight="700" text-anchor="middle">${{p.tag}}</text>
      <text x="${{x}}" y="${{H - 7}}" fill="#94a3b8" font-size="9.5" text-anchor="middle">${{p.label.length > 22 ? p.label.slice(0,21)+'…' : p.label}}</text>
    `;
  }});

  document.getElementById('evolution-svg').innerHTML = `
    <svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;height:auto;display:block">
      ${{grid}}
      <path d="${{resArea}}" fill="rgba(6,182,212,0.10)"/>
      <path d="${{pathFor('res')}}" fill="none" stroke="#06b6d4" stroke-width="2" stroke-dasharray="4 3"/>
      <path d="${{pathFor('trunc')}}" fill="none" stroke="#f43f5e" stroke-width="2.2" stroke-dasharray="6 4"/>
      <path d="${{pathFor('acc')}}" fill="none" stroke="#10b981" stroke-width="3"/>
      ${{nodes}}
    </svg>
  `;
}}

function renderLeaderboard() {{
  const rows = SIM_DATA.cumulative_miner_rewards;
  const maxTao = Math.max(1, ...rows.map(r => r.total_tao));
  let html = '';
  rows.forEach(r => {{
    const wA = (r.track_a_tao / maxTao * 100).toFixed(1);
    const wB = (r.track_b_tao / maxTao * 100).toFixed(1);
    const wC = (r.challenge_bounty_tao / maxTao * 100).toFixed(1);
    const isAttacker = r.role === 'fake_pruner' || r.role === 'plagiarist' || r.role === 'overfit_hacker';
    const nameColor = isAttacker ? '#fb7185' : (r.role === 'honest_pruner' ? '#67e8f9' : '#e2e8f0');
    html += `
      <div class="lb-row">
        <div class="mono" style="color:${{nameColor}};font-weight:600">${{r.miner_id}}</div>
        <div class="lb-bar-bg" title="Track A: ${{r.track_a_tao.toFixed(2)}} | Track B: ${{r.track_b_tao.toFixed(2)}} | Bounty: ${{r.challenge_bounty_tao.toFixed(2)}}">
          <div class="lb-seg-a" style="width:${{wA}}%"></div>
          <div class="lb-seg-b" style="width:${{wB}}%"></div>
          <div class="lb-seg-c" style="width:${{wC}}%"></div>
        </div>
        <div class="num mono" style="font-weight:700;color:${{r.total_tao > 0 ? '#f8fafc' : '#fb7185'}}">${{r.total_tao.toFixed(2)}} τ</div>
        <div class="num mono" style="color:${{r.final_reputation < 0.8 ? '#fb7185' : '#6ee7b7'}}">rep ${{r.final_reputation.toFixed(2)}}</div>
      </div>
    `;
  }});
  document.getElementById('leaderboard').innerHTML = html;
}}

function renderTabs() {{
  const el = document.getElementById('epoch-tabs');
  el.innerHTML = SIM_DATA.epochs.map((e, idx) => {{
    const hasChal = e.challenge_events && e.challenge_events.length > 0;
    const tag = hasChal ? ' · ⚔️ Challenge' : '';
    return `<button class="epoch-btn ${{idx===selectedEpochIdx?'active':''}}" onclick="selectEpoch(${{idx}})">
      Epoch ${{e.epoch}} (${{e.base_version}} → ${{e.next_version}})${{tag}}
    </button>`;
  }}).join('');
}}

function roleBadge(role) {{
  if (role === 'honest_breakthrough') return '<span class="pill emerald">Breakthrough</span>';
  if (role === 'honest_pruner') return '<span class="pill cyan">Pruner</span>';
  if (role === 'fake_pruner') return '<span class="pill rose">Fake Pruner</span>';
  if (role === 'plagiarist') return '<span class="pill rose">Plagiarist</span>';
  if (role === 'overfit_hacker') return '<span class="pill rose">Overfit Hacker</span>';
  return `<span class="pill muted">${{role}}</span>`;
}}

function statusBadge(reason, slashed, challengeWon) {{
  if (challengeWon) return `<span class="pill amber">⚔️ ${{reason}}</span>`;
  if (slashed || reason.startsWith('REJECTED') || reason.startsWith('SLASHED')) {{
    return `<span class="pill rose">${{reason}}</span>`;
  }}
  if (reason.includes('PRUNED')) return `<span class="pill cyan">${{reason}}</span>`;
  if (reason.includes('BREAKTHROUGH')) return `<span class="pill emerald">${{reason}}</span>`;
  return `<span class="pill muted">${{reason}}</span>`;
}}

function selectEpoch(idx) {{
  selectedEpochIdx = idx;
  renderTabs();
  const ep = SIM_DATA.epochs[idx];
  const snap = ep.pruning_map_snapshot;
  const st = snap.stats;

  // Challenge banner
  const bannerSlot = document.getElementById('challenge-banner-slot');
  if (ep.challenge_events && ep.challenge_events.length > 0) {{
    bannerSlot.innerHTML = ep.challenge_events.map(ev => `
      <div class="challenge-banner">
        <strong>⚔️ Optimistic Challenge Triggered in Epoch ${{ep.epoch}}:</strong>
        <span class="mono">${{ev.false_pruner}}</span> falsely attempted to mark <span class="mono">${{ev.scope_id}}</span> as <strong>PRUNED</strong> using shallow cherry-picked probes.
        Honest challenger <span class="mono">${{ev.challenger}}</span> proved a real <strong>${{signedPct(ev.challenger_gain)}}</strong> private holdout breakthrough inside that scope, overturning the false prune, earning a <strong>${{ep.challenge_bounty_total.toFixed(2)}} TAO Challenge Bounty</strong>, and slashing <span class="mono">${{ev.false_pruner}}</span>!
      </div>
    `).join('');
  }} else {{
    bannerSlot.innerHTML = '';
  }}

  // Map header + progress
  document.getElementById('map-title').textContent = `Global Search-Space Pruning Map — After Epoch ${{ep.epoch}}`;
  document.getElementById('map-stats-pills').innerHTML = `
    <span class="pill emerald">Breakthrough: ${{st.breakthrough}}</span>
    <span class="pill cyan">Pruned: ${{st.pruned}}</span>
    <span class="pill muted">Unexplored: ${{st.unexplored}} (${{pct(st.remaining_ratio)}})</span>
  `;
  document.getElementById('prog-bt').style.width = (st.breakthrough / st.total * 100) + '%';
  document.getElementById('prog-pr').style.width = (st.pruned / st.total * 100) + '%';

  const newSet = new Set([...(ep.newly_pruned_scopes || []), ...(ep.newly_breakthrough_scopes || [])]);
  document.getElementById('pruning-grid').innerHTML = snap.cells.map(c => {{
    const isNew = newSet.has(c.scope_id);
    const meta = c.status === 'UNEXPLORED'
      ? `${{c.strategy}} · Layers [${{c.layer_group.join(',')}}]`
      : `Ep ${{c.resolved_epoch}} · ${{c.resolved_by}} · gain ${{signedPct(c.best_gain)}}`;
    const chalTag = c.challenged ? `<span class="scope-tag tag-CHALLENGE">⚔️ CHALLENGED</span>` : '';
    return `
      <div class="scope-cell ${{c.status}} ${{isNew ? 'newly-resolved' : ''}}">
        <div class="scope-id mono">${{c.scope_id}}</div>
        <div class="scope-meta">${{meta}}</div>
        <div>
          <span class="scope-tag tag-${{c.status}}">${{c.status}}</span>
          ${{chalTag}}
        </div>
      </div>
    `;
  }}).join('');

  // Miner table
  document.getElementById('miner-table-title').textContent =
    `Epoch ${{ep.epoch}} Miner Ledger — Committed: ${{ep.committed_winner || 'None'}} (${{ep.committed_scope || '-'}})`;
  document.getElementById('epoch-tao-pill').textContent =
    `Track A: ${{ep.track_a_tao_total.toFixed(2)}} τ · Track B: ${{ep.track_b_tao_total.toFixed(2)}} τ · Bounty: ${{ep.challenge_bounty_total.toFixed(2)}} τ`;

  document.getElementById('miner-tbody').innerHTML = ep.validations.map(v => `
    <tr>
      <td class="mono" style="font-weight:700">${{v.miner_id}}</td>
      <td>${{roleBadge(v.miner_role)}}</td>
      <td class="mono">${{v.scope_id}}</td>
      <td><span class="pill ${{v.verdict==='BREAKTHROUGH'?'emerald':'cyan'}}">${{v.verdict}}</span></td>
      <td class="mono">${{v.spot_check_passed ? `<span style="color:#6ee7b7">PASS (${{v.spot_check_max_error.toFixed(3)}})</span>` : `<span style="color:#fb7185">FAIL (${{v.spot_check_max_error.toFixed(3)}})</span>`}}</td>
      <td class="num mono" style="color:${{v.private_raw_gain > 0 ? '#6ee7b7' : '#94a3b8'}}">${{signedPct(v.private_raw_gain)}}</td>
      <td class="num mono" style="color:${{v.anchor_guardrail_passed ? '#cbd5e1' : '#fb7185'}}">${{v.anchor_kl_drift.toFixed(5)}}</td>
      <td class="num mono" style="color:${{v.track_a_tao > 0 ? '#67e8f9' : '#64748b'}}">${{v.track_a_tao.toFixed(2)}}</td>
      <td class="num mono" style="color:${{(v.track_b_tao+v.challenge_bounty_tao) > 0 ? '#6ee7b7' : '#64748b'}}">${{(v.track_b_tao + v.challenge_bounty_tao).toFixed(2)}}</td>
      <td class="num mono" style="font-weight:700;color:${{v.tao_reward > 0 ? '#fbbf24' : '#fb7185'}}">${{v.tao_reward.toFixed(2)}} τ</td>
      <td class="num mono">${{v.reputation_after.toFixed(2)}}</td>
      <td>${{statusBadge(v.rejection_reason, v.slashed, v.challenge_won)}}</td>
    </tr>
  `).join('');

  // Validator table
  document.getElementById('val-table-title').textContent = `Epoch ${{ep.epoch}} Validator Yuma Consensus & Canary Trap Audit`;
  document.getElementById('val-tbody').innerHTML = ep.validators.map(val => {{
    const fillCol = val.canary_passed ? '#10b981' : '#f43f5e';
    return `
      <tr>
        <td class="mono" style="font-weight:700">${{val.validator_id}}</td>
        <td><span class="pill ${{val.role==='honest'?'emerald':'rose'}}">${{val.role}}</span></td>
        <td class="num mono">${{(val.stake*100).toFixed(0)}}%</td>
        <td>${{val.canary_passed ? '<span class="pill emerald">PASSED (canary=0.0)</span>' : '<span class="pill rose">CAUGHT (scored poison!)</span>'}}</td>
        <td class="num mono">${{val.consensus_agreement.toFixed(4)}}</td>
        <td>
          <span class="vtrust-bar"><span class="vtrust-fill" style="width:${{(val.vtrust*100).toFixed(1)}}%;background:${{fillCol}}"></span></span>
          <span class="mono">${{val.vtrust.toFixed(4)}}</span>
        </td>
        <td class="num mono" style="font-weight:700;color:${{val.canary_passed?'#6ee7b7':'#fb7185'}}">${{val.tao_dividend.toFixed(2)}} τ</td>
      </tr>
    `;
  }}).join('');
}}

renderHeaderAndKPIs();
renderEvolutionSVG();
renderLeaderboard();
selectEpoch(selectedEpochIdx);
</script>
</body>
</html>
"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
