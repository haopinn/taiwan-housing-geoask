// Multi-turn question panel inside the pin panel. The server keeps the conversation state; this script only
// sends the pinned point and feedback, and renders the answer, chart and evidence. All nodes are built with
// createElement, createElementNS and textContent.
(() => {
  'use strict';

  const ASK_SVG_NS = 'http://www.w3.org/2000/svg';
  const ASK_W = 320;
  const ASK_H = 200;
  const ASK_INK = '#192a2d';
  const ASK_MUTED = '#465853';
  const ASK_GRID = '#d6e0db';
  const ASK_SCOPE_COLOR = { nearby: '#1f5f9e', district: '#8b4326', presale: '#6a4c93' };
  const ASK_FIELD_NAMES = {
    analysis: '分析', kind: '類型', months: '期間', building_types: '屋型', radius_m: '半徑', budget_wan: '預算',
    area_ping: '坪數', age_years: '屋齡', rooms: '房數', floor: '樓層', total_floors: '總樓層', pin: '位置', chart: '圖表',
  };
  const ASK_NO_RUN = '本輪沒有執行查詢';

  const askForm = document.querySelector('#ask-form');
  const askInput = document.querySelector('#ask-input');
  const askSubmit = document.querySelector('#ask-submit');
  const askReset = document.querySelector('#ask-reset');
  const askStatus = document.querySelector('#ask-status');
  const askLog = document.querySelector('#ask-log');
  const askNext = document.querySelector('#ask-suggestions');
  const askNextLabel = document.querySelector('#ask-suggestions-label');
  const askNextButtons = document.querySelector('#ask-suggestion-buttons');
  const askStarters = [...askNextButtons.children].map((button) => button.textContent);

  let askThreadId = null;
  let askRequest = null;
  let askLatest = null;   // the answer the suggested questions belong to

  // ---- DOM helpers ----

  function askEl(tag, text, className) {
    const el = document.createElement(tag);
    if (text != null) el.textContent = text;
    if (className) el.className = className;
    return el;
  }

  function askSvgEl(name, attrs = {}) {
    const el = document.createElementNS(ASK_SVG_NS, name);
    for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, String(value));
    return el;
  }

  function askSvgText(x, y, text, attrs = {}) {
    const el = askSvgEl('text', { x, y, fill: ASK_MUTED, 'font-size': 11, ...attrs });
    el.textContent = text;
    return el;
  }

  function askTitled(el, text) {
    const title = askSvgEl('title');
    title.textContent = text;
    el.append(title);
    return el;
  }

  function askTable(head, rows, summary = '圖表資料') {
    const table = askEl('table');
    const thead = askEl('thead');
    const headRow = askEl('tr');
    for (const heading of head) {
      const th = askEl('th', heading);
      th.scope = 'col';
      headRow.append(th);
    }
    thead.append(headRow);
    const tbody = askEl('tbody');
    for (const row of rows) {
      const line = askEl('tr');
      for (const cell of row) line.append(askEl('td', String(cell)));
      tbody.append(line);
    }
    table.append(thead, tbody);
    const wrap = askEl('div', null, 'ask-table');
    wrap.append(table);
    const details = askEl('details');
    details.append(askEl('summary', summary), wrap);
    return details;
  }

  // ---- chart helpers shared by every chart kind ----

  function askNum(value) {
    return Number(value).toLocaleString('zh-Hant-TW', { maximumFractionDigits: 2 });
  }

  function askIsNum(value) {
    return typeof value === 'number' && Number.isFinite(value);
  }

  // A bar with a numeric low and high gets a whisker between them.
  function askHasRange(bar) {
    return askIsNum(bar.low) && askIsNum(bar.high);
  }

  // A withheld histogram group has no count. `few` means it holds 1 to 4 deals; otherwise it is hidden so the
  // total cannot reveal the single thin group.
  function askWithheldText(group) {
    return group.few ? '少於 5 筆' : '不顯示';
  }

  // Marks a withheld slot just above the baseline. Narrow slots get a dot, since `<5` would not fit.
  function askWithheldMark(svg, { cx, base, slot, group, range }) {
    const mark = slot < 14 ? '·' : group.few ? '<5' : '–';
    const reason = group.few ? askWithheldText(group) : '不顯示，以免推算出另一組';
    svg.append(askTitled(askSvgText(cx, base - 3, mark, { 'text-anchor': 'middle', 'font-size': 9 }),
      `${range}：${reason}`));
  }

  // Every group withheld and no count above zero: there is nothing to draw, so a note says why.
  function askHistNote(groups, count) {
    const withheld = groups.filter((group) => !askIsNum(count(group)));
    if (!withheld.length || groups.some((group) => count(group) > 0)) return null;
    const text = withheld.every((group) => group.few) ? '各組都少於 5 筆，不畫直方圖。' : '各組筆數都不顯示，不畫直方圖。';
    return askEl('p', text, 'ask-note');
  }

  function askSvg(title) {
    return askSvgEl('svg', { viewBox: `0 0 ${ASK_W} ${ASK_H}`, width: '100%', role: 'img', 'aria-label': title,
      class: 'ask-plot' });
  }

  // Padding in viewBox units; the top leaves 14 per legend row above the unit label.
  function askPadding(legendRows = 0) {
    return { l: 44, r: 12, t: legendRows ? 22 + 14 * legendRows : 22, b: 30 };
  }

  // Linear scale from a data domain to a pixel range.
  function askLinear(d0, d1, r0, r1) {
    const span = d1 - d0 || 1;
    return (v) => r0 + ((v - d0) * (r1 - r0)) / span;
  }

  // About four round ticks that cover [lo, hi].
  function askTicks(lo, hi, count = 4) {
    if (hi - lo < Number.EPSILON * Math.max(1, Math.abs(lo), Math.abs(hi)) * 16) {
      lo -= 1;
      hi += 1;
    }
    const raw = (hi - lo) / count;
    const mag = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
    const ticks = [];
    for (let k = Math.floor(lo / step); k <= Math.ceil(hi / step); k += 1) {
      ticks.push(Number((k * step).toPrecision(12)));
    }
    return ticks;
  }

  // Gridlines, y tick labels, axis lines and the unit written once above the y axis.
  function askAxes(svg, pad, ticks, yAt, format, unit) {
    const right = ASK_W - pad.r;
    const bottom = ASK_H - pad.b;
    for (const tick of ticks) {
      const y = yAt(tick);
      svg.append(askSvgEl('line', { x1: pad.l, x2: right, y1: y, y2: y, stroke: ASK_GRID, 'stroke-width': 1 }));
      svg.append(askSvgText(pad.l - 6, y, format(tick), { 'text-anchor': 'end', dy: '0.32em' }));
    }
    svg.append(askSvgEl('line', { x1: pad.l, x2: pad.l, y1: pad.t, y2: bottom, stroke: ASK_GRID, 'stroke-width': 1 }));
    svg.append(askSvgEl('line', { x1: pad.l, x2: right, y1: bottom, y2: bottom, stroke: ASK_GRID, 'stroke-width': 1 }));
    svg.append(askSvgText(pad.l, pad.t - 6, unit, { 'text-anchor': 'start' }));
  }

  function askColor(item) {
    return item.color || ASK_SCOPE_COLOR[item.scope] || ASK_MUTED;
  }

  // Entries wrap to a new row before they would pass the right edge; a row is 14 units tall.
  function askLegendLayout(series) {
    const pad = askPadding();
    const right = ASK_W - pad.r;
    let x = pad.l;
    let row = 0;
    const placed = series.map((item) => {
      const width = 13 + askTextWidth(item.name);
      if (x > pad.l && x + width > right) {
        row += 1;
        x = pad.l;
      }
      const entry = { item, x, y: 14 * row };
      x += width + 16;
      return entry;
    });
    return { placed, rows: row + 1 };
  }

  function askLegend({ placed }) {
    const group = askSvgEl('g');
    for (const { item, x, y } of placed) {
      if (item.scope === 'presale') {
        group.append(askSvgEl('line', { x1: x, x2: x + 9, y1: y + 8.5, y2: y + 8.5, stroke: askColor(item),
          'stroke-width': 3, 'stroke-dasharray': '5 4' }));
      } else {
        group.append(askSvgEl('rect', { x, y: y + 4, width: 9, height: 9, fill: askColor(item) }));
      }
      group.append(askSvgText(x + 13, y + 12, item.name, { fill: ASK_INK }));
    }
    return group;
  }

  // Presale series are dashed; the other scopes are solid.
  function askDash(item) {
    return item.scope === 'presale' ? { 'stroke-dasharray': '5 4' } : {};
  }

  // ---- chart kinds ----

  function askLineChart(chart) {
    const original = chart.series || [];
    // District first so the nearby line and dots sit on top.
    const series = [...original].sort((a, b) => (a.scope === 'nearby') - (b.scope === 'nearby'));
    const all = original.flatMap((item) => item.values).filter((v) => v != null);
    if (!all.length) return [askEl('p', '各季樣本不足，不計中位數', 'ask-note')];

    const xs = chart.x || [];
    const n = xs.length;
    const legend = series.length > 1 ? askLegendLayout(series) : null;
    const pad = askPadding(legend ? legend.rows : 0);
    const ticks = askTicks(Math.min(...all), Math.max(...all));
    const yAt = askLinear(ticks[0], ticks[ticks.length - 1], ASK_H - pad.b, pad.t);
    const xAt = (i) => (n > 1 ? pad.l + (i * (ASK_W - pad.l - pad.r)) / (n - 1) : (pad.l + ASK_W - pad.r) / 2);

    const svg = askSvg(chart.title);
    if (legend) svg.append(askLegend(legend));
    askAxes(svg, pad, ticks, yAt, askNum, '萬元/坪');
    const step = Math.max(1, Math.ceil(n / 5));
    askXLabels(svg, xs.map((label, i) => ({ x: xAt(i), text: label, shown: i % step === 0 || i === n - 1 }))
      .filter((item) => item.shown), ASK_H - pad.b + 14);

    for (const item of series) {
      const color = askColor(item);
      // A null value ends the current run; a single value between nulls only gets a dot.
      let d = '';
      let open = false;
      item.values.forEach((v, i) => {
        if (v == null) {
          open = false;
          return;
        }
        d += `${open ? 'L' : 'M'}${xAt(i)} ${yAt(v)}`;
        open = true;
      });
      if (d) {
        svg.append(askSvgEl('path', { d, fill: 'none', stroke: color, 'stroke-width': 2, 'stroke-linejoin': 'round',
          ...askDash(item) }));
      }
      item.values.forEach((v, i) => {
        if (v == null) return;
        const cx = xAt(i);
        const cy = yAt(v);
        svg.append(askSvgEl('circle', { cx, cy, r: 4, fill: color, stroke: '#fff', 'stroke-width': 2 }));
        const hit = askSvgEl('circle', { cx, cy, r: 9, fill: 'transparent' });
        svg.append(askTitled(hit, `${item.name} ${xs[i]}：中位數 ${askNum(v)} 萬元/坪，n ${item.n?.[i] ?? '—'}`));
      });
    }

    const head = ['季度'];
    for (const item of original) head.push(`${item.name} n`, `${item.name} 中位數（萬元/坪）`);
    const rows = xs.map((label, i) => [label, ...original.flatMap((item) => [
      item.n?.[i] ?? '—',
      item.values[i] == null ? '—' : askNum(item.values[i]),
    ])]);
    return [svg, askTable(head, rows)];
  }

  function askEcdfChart(chart) {
    const all = chart.points || [];
    if (!all.length) return [askEl('p', '樣本不足', 'ask-note')];
    const pad = askPadding(false);
    // A few very expensive deals would squash the curve, so the drawing stops at 96%. The table keeps every point.
    const xMax = Math.max(1, chart.budget_wan ?? 0, ...all.filter(([, share]) => share <= 0.96).map(([price]) => price));
    const points = all.filter(([price]) => price <= xMax);
    const xTicks = askTicks(0, xMax);
    const xAt = askLinear(xTicks[0], xTicks[xTicks.length - 1], pad.l, ASK_W - pad.r);
    const yAt = askLinear(0, 1, ASK_H - pad.b, pad.t);
    const percent = (v) => `${Math.round(v * 100)}%`;

    const svg = askSvg(chart.title);
    askAxes(svg, pad, [0, 0.25, 0.5, 0.75, 1], yAt, percent, '累積占比');
    askXLabels(svg, xTicks.map((tick) => ({ x: xAt(tick), text: askNum(tick) })), ASK_H - pad.b + 14);
    svg.append(askSvgText(ASK_W - pad.r, ASK_H - 4, '萬元', { 'text-anchor': 'end' }));

    const d = points.map(([price, share], i) => `${i ? 'L' : 'M'}${xAt(price)} ${yAt(share)}`).join('');
    svg.append(askSvgEl('path', { d, fill: 'none', stroke: askColor(chart), 'stroke-width': 2,
      'stroke-linejoin': 'round' }));

    if (chart.budget_wan != null) {
      const x = xAt(chart.budget_wan);
      // Left of the line the curve is lower, so the label goes at the top; right of it the curve is higher, so the bottom.
      const leftOfLine = x > (pad.l + ASK_W - pad.r) / 2;
      const share = chart.share == null ? '' : ` ${percent(chart.share)}`;
      svg.append(askSvgEl('line', { x1: x, x2: x, y1: pad.t, y2: ASK_H - pad.b, stroke: ASK_MUTED,
        'stroke-width': 1, 'stroke-dasharray': '4 3' }));
      svg.append(askSvgText(leftOfLine ? x - 4 : x + 4, leftOfLine ? pad.t + 12 : ASK_H - pad.b - 6,
        `${askNum(chart.budget_wan)} 萬元以內${share}`, { 'text-anchor': leftOfLine ? 'end' : 'start', fill: ASK_INK }));
    }

    const rows = all.map(([price, share]) => [askNum(price), percent(share)]);
    const parts = [svg, askTable(['價格（萬元）', '累積占比'], rows)];
    if (points.length < all.length) parts.splice(1, 0, askEl('p', '最高價的少數成交未畫出，見圖表資料。', 'ask-note'));
    return parts;
  }

  // Width of a label in viewBox units: ASCII glyphs are about 6.5 wide at 11px, CJK about 11.
  function askTextWidth(text) {
    let width = 0;
    for (const ch of String(text)) width += ch.charCodeAt(0) < 128 ? 6.5 : 11;
    return width;
  }

  // Reserve space for the final tick before thinning intermediate labels.
  function askXLabels(svg, labels, y) {
    if (!labels.length) return;
    const last = labels[labels.length - 1];
    const w = askTextWidth(last.text);
    const limit = last.x - (last.x + w / 2 > ASK_W ? w : w / 2);
    let right = -Infinity;
    labels.forEach(({ x, text }, index) => {
      const width = askTextWidth(text);
      const edge = index === labels.length - 1 && x + width / 2 > ASK_W;
      const left = edge ? x - width : x - width / 2;
      if (left < right + 4 || (index > 0 && index < labels.length - 1 && left + width + 4 > limit)) return;
      svg.append(askSvgText(x, y, text, { 'text-anchor': edge ? 'end' : 'middle' }));
      right = edge ? x : x + width / 2;
    });
  }

  function askBoxChart(chart) {
    const boxes = chart.boxes || [];
    const color = askColor(chart);
    const pad = askPadding(false);
    const values = boxes.flatMap((box) => [box.p10, box.p90]).filter((v) => v != null);
    const ticks = values.length ? askTicks(Math.min(...values), Math.max(...values)) : askTicks(0, 1);
    const yAt = askLinear(ticks[0], ticks[ticks.length - 1], ASK_H - pad.b, pad.t);
    const slot = (ASK_W - pad.l - pad.r) / Math.max(1, boxes.length);
    const width = Math.min(24, slot * 0.5);
    const labelY = ASK_H - pad.b + 14;

    const svg = askSvg(chart.title);
    askAxes(svg, pad, ticks, yAt, askNum, '萬元/坪');
    boxes.forEach((box, i) => {
      const cx = pad.l + slot * (i + 0.5);
      if (box.median == null) {
        svg.append(askSvgText(cx, (pad.t + ASK_H - pad.b) / 2, '樣本不足', { 'text-anchor': 'middle', 'font-size': 10 }));
      } else {
        const tip = `${box.label}：中位數 ${askNum(box.median)} 萬元/坪；中間一半 ${askNum(box.p25)}–${askNum(box.p75)}；` +
          `10%–90% ${askNum(box.p10)}–${askNum(box.p90)}；n ${box.n}`;
        svg.append(askTitled(askSvgEl('line', { x1: cx, x2: cx, y1: yAt(box.p90), y2: yAt(box.p10),
          stroke: color, 'stroke-width': 1 }), tip));
        svg.append(askTitled(askSvgEl('rect', { x: cx - width / 2, y: yAt(box.p75), width,
          height: yAt(box.p25) - yAt(box.p75), fill: color, 'fill-opacity': 0.15, stroke: color,
          'stroke-width': 2 }), tip));
        svg.append(askTitled(askSvgEl('line', { x1: cx - width / 2, x2: cx + width / 2, y1: yAt(box.median),
          y2: yAt(box.median), stroke: color, 'stroke-width': 2 }), tip));
      }
      svg.append(askSvgText(cx, labelY, box.label, { 'text-anchor': 'middle', fill: ASK_INK }));
      svg.append(askSvgText(cx, labelY + 12, `n ${box.n}`, { 'text-anchor': 'middle' }));
    });
    const cell = (v) => (v == null ? '—' : askNum(v));
    const rows = boxes.map((box) => [box.label, box.n, cell(box.p10), cell(box.p25), cell(box.median),
      cell(box.p75), cell(box.p90)]);
    return [svg, askEl('p', '盒子是中間一半的成交，線段是 10%–90%。', 'ask-note'),
      askTable(['屋型', 'n', 'P10', 'P25', '中位數', 'P75', 'P90'], rows)];
  }

  function askHistChart(chart) {
    const bins = chart.bins || [];
    const range = (bin) => (bin.to == null ? `${askNum(bin.from)} 萬元以上` : `${askNum(bin.from)}–${askNum(bin.to)} 萬元`);
    const table = askTable(['成交總價', 'n'], bins.map((bin) => [range(bin), askIsNum(bin.n) ? bin.n : askWithheldText(bin)]));
    const note = askHistNote(bins, (bin) => bin.n);
    if (note) return [note, table];

    const pad = askPadding(false);
    const ticks = askTicks(0, Math.max(1, ...bins.map((bin) => bin.n).filter(askIsNum)));
    const yAt = askLinear(ticks[0], ticks[ticks.length - 1], ASK_H - pad.b, pad.t);
    const slot = (ASK_W - pad.l - pad.r) / Math.max(1, bins.length);
    const color = askColor(chart);
    const base = yAt(0);
    const gap = 2;

    const svg = askSvg(chart.title);
    askAxes(svg, pad, ticks, yAt, askNum, '筆');
    bins.forEach((bin, i) => {
      if (!askIsNum(bin.n)) {
        askWithheldMark(svg, { cx: pad.l + slot * (i + 0.5), base, slot, group: bin, range: range(bin) });
        return;
      }
      const x0 = pad.l + slot * i + gap / 2;
      const x1 = pad.l + slot * (i + 1) - gap / 2;
      const top = yAt(bin.n);
      // Rounded top corners, square on the baseline.
      const radius = Math.min(4, (x1 - x0) / 2, base - top);
      const d = `M${x0} ${base}V${top + radius}Q${x0} ${top} ${x0 + radius} ${top}H${x1 - radius}` +
        `Q${x1} ${top} ${x1} ${top + radius}V${base}Z`;
      svg.append(askTitled(askSvgEl('path', { d, fill: color }), `${range(bin)}：${askNum(bin.n)} 筆`));
    });
    const edges = bins.map((bin, i) => ({ x: pad.l + slot * i, bin, i })).filter(({ i }) => i % 2 === 0);
    askXLabels(svg, edges.map(({ x, bin, i }) => ({
      x, text: i === bins.length - 1 ? `${askNum(bin.from)}+` : askNum(bin.from),
    })), ASK_H - pad.b + 14);
    return [svg, table];
  }

  // Hover text for one bar; n and the range appear only when the bar has them.
  function askBarTip(bar, unit) {
    const value = bar.value == null ? '樣本不足' : `${askNum(bar.value)} ${unit}`;
    const range = askHasRange(bar) ? `，區間 ${askNum(bar.low)}–${askNum(bar.high)}` : '';
    const n = bar.n == null ? '' : `，n ${bar.n}`;
    return `${bar.name}：${value}${range}${n}`;
  }

  // Vertical bars side by side in each group; used for up to four groups.
  function askBarColumns(svg, chart, groups, legend, ticks) {
    const unit = chart.unit || '';
    const pad = { ...askPadding(false), t: 22 + 14 * legend.length };
    const yAt = askLinear(ticks[0], ticks[ticks.length - 1], ASK_H - pad.b, pad.t);
    const y0 = yAt(0);
    const slot = (ASK_W - pad.l - pad.r) / Math.max(1, groups.length);
    const labelY = ASK_H - pad.b + 14;

    legend.forEach((bar, i) => {
      svg.append(askSvgEl('rect', { x: pad.l, y: 3 + 14 * i, width: 9, height: 9, fill: askColor(bar) }));
      svg.append(askSvgText(pad.l + 13, 11 + 14 * i, bar.name, { fill: ASK_INK }));
    });
    askAxes(svg, pad, ticks, yAt, askNum, unit);
    svg.append(askSvgEl('line', { x1: pad.l, x2: ASK_W - pad.r, y1: y0, y2: y0, stroke: ASK_MUTED, 'stroke-width': 1 }));
    groups.forEach((group, gi) => {
      const k = group.bars.length;
      const width = Math.min(24, Math.max(2, (slot * 0.7 - 2 * (k - 1)) / k));
      const total = k * width + 2 * (k - 1);
      const center = pad.l + slot * (gi + 0.5);
      group.bars.forEach((bar, bi) => {
        const x = center - total / 2 + bi * (width + 2);
        const tip = askBarTip(bar, unit);
        if (bar.value == null) {
          svg.append(askTitled(askSvgText(x + width / 2, y0 - 4, '樣本不足', { 'text-anchor': 'middle',
            'font-size': 9 }), tip));
          return;
        }
        const yv = yAt(bar.value);
        svg.append(askTitled(askSvgEl('rect', { x, y: Math.min(y0, yv), width, height: Math.abs(yv - y0),
          fill: askColor(bar) }), tip));
        if (askHasRange(bar)) {
          svg.append(askTitled(askSvgEl('line', { x1: x + width / 2, x2: x + width / 2, y1: yAt(bar.high),
            y2: yAt(bar.low), stroke: ASK_MUTED, 'stroke-width': 1 }), tip));
        }
        // The value sits at the tip: above a positive bar, below a negative one.
        const above = bar.value >= 0;
        svg.append(askSvgText(x + width / 2, above ? yv - 3 : yv + 10, askNum(bar.value),
          { 'text-anchor': 'middle', fill: ASK_INK, 'font-size': 10 }));
      });
      const per = Math.max(2, Math.floor(slot / 11));
      const lines = [];
      for (let i = 0; i < group.label.length; i += per) lines.push(group.label.slice(i, i + per));
      lines.slice(0, 2).forEach((line, li) => {
        svg.append(askSvgText(center, labelY + 12 * li, line, { 'text-anchor': 'middle', fill: ASK_INK }));
      });
    });
  }

  // Horizontal bars, one row per group: label column on the left, values in a column on the right.
  // Used when there are more than four groups, so long labels never collide.
  function askBarRows(svg, chart, groups, legend, ticks) {
    const unit = chart.unit || '';
    const pad = { l: 118, r: 46, t: 22 + 14 * legend.length, b: 24 };
    const bottom = ASK_H - pad.b;
    const xAt = askLinear(ticks[0], ticks[ticks.length - 1], pad.l, ASK_W - pad.r);
    const x0 = xAt(0);
    const rowH = (bottom - pad.t) / Math.max(1, groups.length);

    legend.forEach((bar, i) => {
      svg.append(askSvgEl('rect', { x: pad.l, y: 3 + 14 * i, width: 9, height: 9, fill: askColor(bar) }));
      svg.append(askSvgText(pad.l + 13, 11 + 14 * i, bar.name, { fill: ASK_INK }));
    });
    svg.append(askSvgText(ASK_W, pad.t - 6, unit, { 'text-anchor': 'end' }));
    for (const tick of ticks) {
      const x = xAt(tick);
      svg.append(askSvgEl('line', { x1: x, x2: x, y1: pad.t, y2: bottom, stroke: ASK_GRID, 'stroke-width': 1 }));
      svg.append(askSvgText(x, bottom + 13, askNum(tick), { 'text-anchor': 'middle' }));
    }
    svg.append(askSvgEl('line', { x1: x0, x2: x0, y1: pad.t, y2: bottom, stroke: ASK_MUTED, 'stroke-width': 1 }));
    groups.forEach((group, gi) => {
      const k = group.bars.length;
      const center = pad.t + rowH * (gi + 0.5);
      const height = Math.min(12, Math.max(2, (rowH * 0.7 - 2 * (k - 1)) / k));
      const total = k * height + 2 * (k - 1);
      svg.append(askSvgText(4, center, group.label, { fill: ASK_INK, dy: '0.32em' }));
      group.bars.forEach((bar, bi) => {
        const y = center - total / 2 + bi * (height + 2);
        const cy = y + height / 2;
        const tip = askBarTip(bar, unit);
        if (bar.value == null) {
          svg.append(askTitled(askSvgText(x0 + 4, cy, '樣本不足', { 'font-size': 9, dy: '0.32em' }), tip));
          svg.append(askSvgText(ASK_W - 2, cy, '—', { 'text-anchor': 'end', fill: ASK_INK, 'font-size': 10,
            dy: '0.32em' }));
          return;
        }
        const xv = xAt(bar.value);
        svg.append(askTitled(askSvgEl('rect', { x: Math.min(x0, xv), y, width: Math.abs(xv - x0), height,
          fill: askColor(bar) }), tip));
        if (askHasRange(bar)) {
          svg.append(askTitled(askSvgEl('line', { x1: xAt(bar.low), x2: xAt(bar.high), y1: cy, y2: cy,
            stroke: ASK_MUTED, 'stroke-width': 1 }), tip));
        }
        svg.append(askSvgText(ASK_W - 2, cy, askNum(bar.value), { 'text-anchor': 'end', fill: ASK_INK,
          'font-size': 10, dy: '0.32em' }));
      });
    });
  }

  function askBarsChart(chart) {
    const groups = chart.groups || [];
    const bars = groups.flatMap((group) => group.bars);
    const hasRange = bars.some(askHasRange);
    const hasN = bars.some((bar) => bar.n != null);
    const values = bars.flatMap((bar) => [bar.value, bar.low, bar.high]).filter(askIsNum);
    const ticks = askTicks(Math.min(0, ...values), Math.max(0, ...values));
    // Legend from the first group with two bars; one line per entry so long names do not collide.
    const legend = (groups.find((group) => group.bars.length > 1) || { bars: [] }).bars;

    const svg = askSvg(chart.title);
    if (groups.length > 4) askBarRows(svg, chart, groups, legend, ticks);
    else askBarColumns(svg, chart, groups, legend, ticks);

    const head = ['分組', '長條'];
    if (hasN) head.push('n');
    head.push(chart.unit || '值');
    if (hasRange) head.push('低', '高');
    const rows = groups.flatMap((group) => group.bars.map((bar) => {
      const row = [group.label, bar.name];
      if (hasN) row.push(bar.n ?? '—');
      row.push(bar.value == null ? '樣本不足' : askNum(bar.value));
      if (hasRange) row.push(askHasRange(bar) ? askNum(bar.low) : '—', askHasRange(bar) ? askNum(bar.high) : '—');
      return row;
    }));
    return [svg, askTable(head, rows)];
  }

  function askScatterChart(chart) {
    const points = chart.points || [];
    if (!points.length) return [askEl('p', '樣本不足', 'ask-note')];
    const pad = askPadding(false);
    const ages = askTicks(0, Math.max(...points.map(([age]) => age)));
    const prices = askTicks(Math.min(...points.map(([, price]) => price)), Math.max(...points.map(([, price]) => price)));
    const xAt = askLinear(ages[0], ages[ages.length - 1], pad.l, ASK_W - pad.r);
    const yAt = askLinear(prices[0], prices[prices.length - 1], ASK_H - pad.b, pad.t);
    const color = askColor(chart);

    const svg = askSvg(chart.title);
    askAxes(svg, pad, prices, yAt, askNum, chart.unit);
    askXLabels(svg, ages.map((tick) => ({ x: xAt(tick), text: askNum(tick) })), ASK_H - pad.b + 14);
    svg.append(askSvgText(ASK_W - pad.r, ASK_H - 4, chart.x_label, { 'text-anchor': 'end' }));
    // Public points carry a third element: the number of deals a median stands for.
    const counted = points.some(([, , n]) => askIsNum(n));
    for (const [age, price, n] of points) {
      const place = `${askNum(age)} 年，${askNum(price)} 萬元/坪`;
      const tip = askIsNum(n) ? `${n} 筆成交的中位數：${place}` : place;
      svg.append(askTitled(askSvgEl('circle', { cx: xAt(age), cy: yAt(price), r: 3, fill: color, stroke: 'none',
        'fill-opacity': 0.45 }), tip));
    }
    const head = ['屋齡（年）', '單價（萬元/坪）'];
    if (counted) head.push('n');
    const rows = points.map(([age, price, n]) => {
      const row = [askNum(age), askNum(price)];
      if (counted) row.push(askCell(n));
      return row;
    });
    return [svg, askTable(head, rows)];
  }

  // Dispatch by chart kind. Add a kind by adding one entry here.
  const ASK_CHARTS = { line: askLineChart, ecdf: askEcdfChart, box: askBoxChart, hist: askHistChart,
    bars: askBarsChart, scatter: askScatterChart };

  function askChart(chart) {
    if (!chart) return null;
    // create_chart payloads carry chart.rows; the older kinds below keep their own shapes.
    if (Array.isArray(chart.rows)) return askRowsFigure(chart);
    if (!Object.hasOwn(ASK_CHARTS, chart.kind)) return null;
    const figure = askEl('figure', null, 'ask-chart');
    figure.append(askEl('figcaption', chart.title));
    figure.append(...ASK_CHARTS[chart.kind](chart));
    return figure;
  }

  // ---- create_chart rows (落釘問答出圖) ----
  // Reads chart.rows only. A null y is a gap: the line breaks and no bar is drawn. It is never plotted as zero.

  const ASK_TYPE_NAMES = { apartment: '公寓', midrise: '華廈', highrise: '住宅大樓' };
  const ASK_TYPE_COLORS = { 公寓: '#1f5f9e', 華廈: '#8b4326', 住宅大樓: '#2e7d5b' };
  const ASK_PALETTE = ['#6a4c93', '#a0522d', '#3b7f8c', '#7a6a1f', '#9c3d6b', '#2f6b3a', '#5a5f9e', '#8a5a00'];
  const ASK_HIST_COLOR = '#1f5f9e';
  const ASK_REASONS = {
    no_data: '沒有成交或租約資料',
    nonpositive_price: '單價含零或負值',
    insufficient_sample: '某一年或租約少於 20 筆',
  };

  // Building-type keys become their Chinese labels; other values are shown as they are.
  function askLabel(value) {
    return Object.hasOwn(ASK_TYPE_NAMES, value) ? ASK_TYPE_NAMES[value] : String(value);
  }

  function askSeriesName(row) {
    return row.color == null ? '' : askLabel(row.color);
  }

  // Building-type labels keep fixed colours; other names hash into the palette, so one name keeps one colour.
  function askNameColor(name) {
    if (!name) return ASK_SCOPE_COLOR.nearby;
    if (Object.hasOwn(ASK_TYPE_COLORS, name)) return ASK_TYPE_COLORS[name];
    let hash = 0;
    for (const ch of name) hash = (hash * 31 + ch.codePointAt(0)) % 9973;
    return ASK_PALETTE[hash % ASK_PALETTE.length];
  }

  // The unit is added to a label only when the label does not already name it.
  function askAxisLabel(label, unit) {
    return unit && !String(label).includes(unit) ? `${label}（${unit}）` : String(label);
  }

  function askPlotLabel(label, unit) {
    const text = askAxisLabel(label, unit);
    return askTextWidth(text) > ASK_W - 60 ? '公式（詳見圖表資料）' : text;
  }

  function askCell(value) {
    return askIsNum(value) ? askNum(value) : '—';
  }

  // Rows keyed by x and series, so a combination that has no row reads as absent, not as zero.
  function askGrid(rows) {
    const xs = [...new Set(rows.map((row) => row.x))];
    const names = [...new Set(rows.map(askSeriesName))];
    const cells = new Map(rows.map((row) => [JSON.stringify([askSeriesName(row), row.x]), row]));
    return { xs, names, at: (name, x) => cells.get(JSON.stringify([name, x])) };
  }

  function askRowTip(chart, row, name) {
    const head = [name, row.x].filter((part) => part != null && part !== '').join(' ');
    const value = askIsNum(row.y) ? `${askNum(row.y)} ${chart.y_unit || ''}`.trim() : '樣本不足';
    return `${head}：${value}，n ${row.n ?? '—'}`;
  }

  function askRowsLine(chart) {
    const grid = askGrid(chart.rows);
    const values = chart.rows.map((row) => row.y).filter(askIsNum);
    if (!values.length) return [askEl('p', '各期樣本不足，不計統計值，因此不畫線。', 'ask-note')];
    const legend = grid.names.length > 1 ? askLegendLayout(grid.names.map((name) => ({ name, color: askNameColor(name) })))
      : null;
    const pad = askPadding(legend ? legend.rows : 0);
    const ticks = askTicks(Math.min(...values), Math.max(...values));
    const yAt = askLinear(ticks[0], ticks[ticks.length - 1], ASK_H - pad.b, pad.t);
    const n = grid.xs.length;
    const xAt = (i) => (n > 1 ? pad.l + (i * (ASK_W - pad.l - pad.r)) / (n - 1) : (pad.l + ASK_W - pad.r) / 2);

    const svg = askSvg(chart.title);
    if (legend) svg.append(askLegend(legend));
    askAxes(svg, pad, ticks, yAt, askNum, chart.y_unit || '');
    // The first and last periods are always labelled; the rest are thinned so labels never touch.
    const step = Math.max(1, Math.ceil(n / 5));
    askXLabels(svg, grid.xs.map((x, i) => ({ x: xAt(i), text: x ?? '—' }))
      .filter((_, i) => i % step === 0 || i === n - 1), ASK_H - pad.b + 14);

    for (const name of grid.names) {
      const color = askNameColor(name);
      let d = '';
      let open = false;
      grid.xs.forEach((x, i) => {
        const row = grid.at(name, x);
        if (!row || !askIsNum(row.y)) {
          open = false;  // a gap ends the run
          return;
        }
        d += `${open ? 'L' : 'M'}${xAt(i)} ${yAt(row.y)}`;
        open = true;
      });
      if (d) svg.append(askSvgEl('path', { d, fill: 'none', stroke: color, 'stroke-width': 2, 'stroke-linejoin': 'round' }));
      grid.xs.forEach((x, i) => {
        const row = grid.at(name, x);
        if (!row || !askIsNum(row.y)) return;
        const cx = xAt(i);
        const cy = yAt(row.y);
        svg.append(askSvgEl('circle', { cx, cy, r: 3.5, fill: color, stroke: '#fff', 'stroke-width': 1.5 }));
        svg.append(askTitled(askSvgEl('circle', { cx, cy, r: 9, fill: 'transparent' }), askRowTip(chart, row, name)));
      });
    }
    return [svg];
  }

  function askRowsBars(chart) {
    const grid = askGrid(chart.rows);
    const values = chart.rows.map((row) => row.y).filter(askIsNum);
    if (!values.length) return [askEl('p', '樣本不足，不計統計值，因此不畫長條。', 'ask-note')];
    // One series keeps the metric name as its bar name; several series get a legend.
    const series = grid.names.map((name) => ({ name: name || chart.y_label, color: askNameColor(name) }));
    const groups = grid.xs.map((x) => ({
      label: x ?? '—',
      bars: series.map((item, i) => {
        const row = grid.at(grid.names[i], x);
        return { name: item.name, color: item.color, value: row && askIsNum(row.y) ? row.y : null,
          n: row ? row.n : null };
      }),
    }));
    const ticks = askTicks(Math.min(0, ...values), Math.max(0, ...values));
    const svg = askSvg(chart.title);
    const shim = { unit: chart.y_unit || '' };
    const legend = series.length > 1 ? series : [];
    if (groups.length > 4) askBarRows(svg, shim, groups, legend, ticks);
    else askBarColumns(svg, shim, groups, legend, ticks);
    return [svg];
  }

  function askRowsHist(chart) {
    const bins = chart.rows;
    const note = askHistNote(bins, (bin) => bin.y);
    if (note) return [note];
    if (!bins.some((bin) => bin.n > 0)) return [askEl('p', '此範圍沒有符合條件的成交，不畫直方圖。', 'ask-note')];
    const pad = askPadding(false);
    const ticks = askTicks(0, Math.max(1, ...bins.map((bin) => bin.y).filter(askIsNum)));
    const yAt = askLinear(ticks[0], ticks[ticks.length - 1], ASK_H - pad.b, pad.t);
    const slot = (ASK_W - pad.l - pad.r) / bins.length;
    const base = yAt(0);

    const svg = askSvg(chart.title);
    askAxes(svg, pad, ticks, yAt, askNum, chart.y_unit || '');
    bins.forEach((bin, i) => {
      const range = `${askNum(bin.from)}–${askNum(bin.to)}${chart.x_unit || ''}`;
      if (!askIsNum(bin.y)) {
        askWithheldMark(svg, { cx: pad.l + slot * (i + 0.5), base, slot, group: bin, range });
        return;
      }
      const top = yAt(bin.y);
      const tip = `${range}：${askNum(bin.n)} 筆`;
      svg.append(askTitled(askSvgEl('rect', { x: pad.l + slot * i + 1, y: top, width: Math.max(1, slot - 2),
        height: base - top, fill: ASK_HIST_COLOR }), tip));
    });
    // Bin edges: the first and last edge are always labelled, the rest are thinned.
    const n = bins.length;
    const cut = Math.max(1, Math.ceil((n + 1) / 6));
    const edges = bins.map((bin, i) => ({ x: pad.l + slot * i, text: askNum(bin.from), i }));
    edges.push({ x: ASK_W - pad.r, text: askNum(bins[n - 1].to), i: n });
    askXLabels(svg, edges.filter(({ i }) => i % cut === 0 || i === n).map(({ x, text }) => ({ x, text })),
      ASK_H - pad.b + 14);
    svg.append(askSvgText(ASK_W - pad.r, ASK_H - 4, askPlotLabel(chart.x_label, chart.x_unit), { 'text-anchor': 'end' }));
    return [svg];
  }

  function askRowsScatter(chart) {
    const points = chart.rows.filter((row) => askIsNum(row.x) && askIsNum(row.y));
    if (!points.length) {
      // A count of 1 to 4 deals is withheld, so the chart says so rather than just having no points.
      const withheld = askIsNum(chart.n) && chart.n > 0 && !chart.rows.length && !chart.estimate;
      return [askEl('p', withheld ? '不足 5 筆，不畫散點。' : '沒有可畫的點，見下方圖表資料。', 'ask-note')];
    }
    const names = [...new Set(points.map(askSeriesName))];
    const legend = names.length > 1 ? askLegendLayout(names.map((name) => ({ name, color: askNameColor(name) }))) : null;
    const pad = askPadding(legend ? legend.rows : 0);
    const xTicks = askTicks(Math.min(...points.map((row) => row.x)), Math.max(...points.map((row) => row.x)));
    const yTicks = askTicks(Math.min(...points.map((row) => row.y)), Math.max(...points.map((row) => row.y)));
    const xAt = askLinear(xTicks[0], xTicks[xTicks.length - 1], pad.l, ASK_W - pad.r);
    const yAt = askLinear(yTicks[0], yTicks[yTicks.length - 1], ASK_H - pad.b, pad.t);

    const svg = askSvg(chart.title);
    if (legend) svg.append(askLegend(legend));
    askAxes(svg, pad, yTicks, yAt, askNum, askPlotLabel(chart.y_label, chart.y_unit));
    // Dashed zero lines where an axis crosses zero, so negative values read against them.
    if (xTicks[0] < 0 && xTicks[xTicks.length - 1] > 0) {
      const x0 = xAt(0);
      svg.append(askSvgEl('line', { x1: x0, x2: x0, y1: pad.t, y2: ASK_H - pad.b, stroke: ASK_MUTED, 'stroke-width': 1,
        'stroke-dasharray': '3 3' }));
    }
    if (yTicks[0] < 0 && yTicks[yTicks.length - 1] > 0) {
      const y0 = yAt(0);
      svg.append(askSvgEl('line', { x1: pad.l, x2: ASK_W - pad.r, y1: y0, y2: y0, stroke: ASK_MUTED, 'stroke-width': 1,
        'stroke-dasharray': '3 3' }));
    }
    askXLabels(svg, xTicks.map((tick) => ({ x: xAt(tick), text: askNum(tick) })), ASK_H - pad.b + 14);
    svg.append(askSvgText(ASK_W - pad.r, ASK_H - 4, askPlotLabel(chart.x_label, chart.x_unit), { 'text-anchor': 'end' }));

    // Selected area drawn last so it sits on top; its label is only written for that point.
    const sorted = [...points].sort((a, b) => Number(a.selected === true) - Number(b.selected === true));
    for (const row of sorted) {
      const cx = xAt(row.x);
      const cy = yAt(row.y);
      const selected = row.selected === true;
      const dot = askSvgEl('circle', { cx, cy, r: selected ? 6 : 3.5, fill: askNameColor(askSeriesName(row)),
        'fill-opacity': selected ? 1 : 0.6, stroke: selected ? ASK_INK : '#fff', 'stroke-width': selected ? 2 : 1 });
      svg.append(askTitled(dot, askPointTip(chart, row)));
      if (selected && row.label) {
        const right = cx > (pad.l + ASK_W - pad.r) / 2;
        const ty = cy - 9 > pad.t ? cy - 9 : cy + 17;
        svg.append(askSvgText(right ? cx - 8 : cx + 8, ty, row.label, { 'text-anchor': right ? 'end' : 'start',
          fill: ASK_INK, 'font-weight': 700 }));
      }
    }
    return [svg];
  }

  function askPointTip(chart, row) {
    if (!chart.estimate && row.n > 1) {
      return `${row.n} 筆成交的中位數：${askNum(row.x)}${chart.x_unit || ''}，${askNum(row.y)}${chart.y_unit || ''}`;
    }
    const place = row.label ? `${row.label}：` : '';
    const counts = row.label ? `期初 n ${row.n_start}、期末 n ${row.n_end}、租約 n ${row.n_rent}` : `n ${row.n ?? '—'}`;
    const picked = row.selected ? '（圖釘所在）' : '';
    return `${place}${askNum(row.x)}${chart.x_unit || ''}，${askNum(row.y)}${chart.y_unit || ''}，${counts}${picked}`;
  }

  // Count, period, scope and notes. Counts are not added up when the chart's n is null (overlapping scopes).
  function askRowsMeta(chart) {
    const span = chart.window || {};
    const period = 'start_year' in span ? `${span.start_year} 至 ${span.end_year} 年（完整年度）`
      : span.start ? `${span.start} 至 ${span.end}` : null;
    const count = chart.n == null ? '各組分列，範圍可能重疊，不加總'
      : chart.estimate ? `共 ${askNum(chart.n)} 個區域` : `共 ${askNum(chart.n)} 筆`;
    const lines = [];
    if (period) lines.push(`期間：${period}`);
    lines.push(`範圍：${chart.n == null ? '各組分別列示' : chart.scope_label}`);
    lines.push(count);
    const picked = chart.rows.find((row) => row.selected === true);
    if (picked) lines.push(`圖釘所在：${picked.label}，期初 n ${picked.n_start}、期末 n ${picked.n_end}、租約 n ${picked.n_rent}`);
    const nodes = lines.map((text) => askEl('p', text, 'ask-meta'));
    if (chart.missing) {
      nodes.push(askEl('p', chart.estimate ? `${askNum(chart.missing)} 個區域缺少所選指標，未列入散點。`
        : `另有 ${askNum(chart.missing)} 筆缺少所需欄位，未納入圖表。`, 'ask-note'));
    }
    for (const warning of chart.warnings || []) nodes.push(askEl('p', warning, 'ask-note'));
    if (chart.bin_rule) nodes.push(askEl('p', `分組規則：${chart.bin_rule}`, 'ask-note'));
    return nodes;
  }

  function askGridDetails(chart) {
    const grid = askGrid(chart.rows);
    const head = [chart.x_label || '分組'];
    for (const name of grid.names) {
      const lead = name ? `${name}　` : '';
      head.push(`${lead}n`, `${lead}${askAxisLabel(chart.y_label, chart.y_unit)}`);
    }
    const rows = grid.xs.map((x) => [x ?? '—', ...grid.names.flatMap((name) => {
      const row = grid.at(name, x);
      if (!row) return ['—', '—'];
      return [askCell(row.n), askIsNum(row.y) ? askNum(row.y) : '樣本不足'];
    })]);
    return [askTable(head, rows)];
  }

  function askHistDetails(chart) {
    const rows = chart.rows.map((bin) => [`${askNum(bin.from)}–${askNum(bin.to)}`,
      askIsNum(bin.n) ? askCell(bin.n) : askWithheldText(bin), askCell(bin.y)]);
    return [askTable([askAxisLabel(chart.x_label, chart.x_unit), 'n', askAxisLabel(chart.y_label, chart.y_unit)], rows)];
  }

  function askExcludedDetails(chart) {
    const excluded = chart.excluded || [];
    if (!excluded.length) return [];
    const rows = excluded.map((item) => [
      item.label ?? (item.town === item.county ? item.county : `${item.county}${item.town}`),
      Object.hasOwn(ASK_REASONS, item.reason) ? ASK_REASONS[item.reason] : '未納入（原因未註明）',
      askCell(item.counts?.n_start), askCell(item.counts?.n_end), askCell(item.counts?.n_rent),
    ]);
    return [askTable(['區域', '未納入原因', '期初 n', '期末 n', '租約 n'], rows, `未納入的區域（${excluded.length}）`)];
  }

  function askScatterDetails(chart) {
    const area = chart.estimate;
    const xHead = askAxisLabel(chart.x_label, chart.x_unit);
    const yHead = askAxisLabel(chart.y_label, chart.y_unit);
    // The n column appears only when some group stands for more than one deal.
    const counted = chart.rows.some((row) => row.n > 1);
    const parts = area
      ? [askTable(['區域', '圖釘所在', xHead, yHead, '期初 n', '期末 n', '租約 n'], chart.rows.map((row) => [
        row.label ?? '—', row.selected ? '是' : '', askCell(row.x), askCell(row.y),
        askCell(row.n_start), askCell(row.n_end), askCell(row.n_rent),
      ]))]
      : [askTable(counted ? [xHead, yHead, '分組', 'n'] : [xHead, yHead, '分組'], chart.rows.map((row) => {
        const cells = [askCell(row.x), askCell(row.y), askSeriesName(row) || '—'];
        return counted ? [...cells, askCell(row.n)] : cells;
      }))];
    return [...parts, ...askExcludedDetails(chart)];
  }

  const ASK_ROWS = {
    line: { draw: askRowsLine, details: askGridDetails },
    bars: { draw: askRowsBars, details: askGridDetails },
    hist: { draw: askRowsHist, details: askHistDetails },
    scatter: { draw: askRowsScatter, details: askScatterDetails },
  };

  // Every rows chart gets a figure with the same parts: title, drawing or note, meta and details table.
  function askRowsFigure(chart) {
    if (!Object.hasOwn(ASK_ROWS, chart.kind)) return null;
    const { draw, details } = ASK_ROWS[chart.kind];
    const figure = askEl('figure', null, 'ask-chart');
    figure.append(askEl('figcaption', chart.title), ...draw(chart), ...askRowsMeta(chart), ...details(chart));
    return figure;
  }

  // ---- evidence ----

  function askPre(text) {
    const pre = askEl('pre');
    pre.append(askEl('code', text));
    return pre;
  }

  function askSqlList(entries) {
    const wrap = askEl('div');
    if (!entries.length) {
      wrap.append(askEl('p', ASK_NO_RUN));
      return wrap;
    }
    for (const entry of entries) {
      wrap.append(askEl('p', entry.name, 'ask-caption'));
      wrap.append(askPre(entry.sql));
      wrap.append(askPre(JSON.stringify(entry.params, null, 2)));
    }
    return wrap;
  }

  function askSteps(steps) {
    const ol = askEl('ol');
    for (const step of steps) ol.append(askEl('li', `${step.node}　${step.ms} ms　${step.status}`));
    return ol;
  }

  function askItems(items) {
    const dl = askEl('dl', null, 'ask-items');
    for (const item of items) {
      dl.append(askEl('dt', item.label));
      const value = item.origin ? `${item.value}（${item.origin}）` : String(item.value);
      dl.append(askEl('dd', value));
    }
    return dl;
  }

  function askEvidence(sections) {
    const details = askEl('details', null, 'ask-evidence');
    details.append(askEl('summary', 'Analysis Evidence'));
    for (const section of sections || []) {
      details.append(askEl('h4', section.title));
      if (Array.isArray(section.sql)) details.append(askSqlList(section.sql));
      if (Array.isArray(section.steps)) details.append(askSteps(section.steps));
      if (Array.isArray(section.items)) details.append(askItems(section.items));
    }
    return details;
  }

  // ---- feedback on one turn: 👍, or 👎 with optional reasons ----

  const ASK_FEEDBACK_REASONS = [
    ['wrong_numbers', '數字或結果有誤'],
    ['misunderstood', '誤解問題（範圍、期間、屋型不對）'],
    ['bad_chart', '圖表不對或看不懂'],
    ['wrongly_refused', '不該拒答或追問'],
    ['slow', '回答太慢'],
  ];

  // Sends one feedback record for a turn and disables the given controls while it is in flight.
  // Resolves true when saved; on failure it writes the server's message (or a fallback) into status.
  async function askPostFeedback(data, payload, controls, status) {
    controls.forEach((el) => { el.disabled = true; });
    try {
      const response = await fetch('/api/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ thread_id: data.thread_id, turn: data.turn, ...payload }),
        cache: 'no-store',
      });
      if (response.ok) return true;
      const body = await response.json().catch(() => ({}));
      status.textContent = typeof body.detail === 'string' ? body.detail : '無法送出回饋。';
    } catch (error) {
      status.textContent = '無法送出回饋。';
    } finally {
      controls.forEach((el) => { el.disabled = false; });
    }
    return false;
  }

  function askFeedback(data) {
    const rateButton = (text, label) => {
      const button = askEl('button', text);
      button.type = 'button';
      button.title = label;
      button.setAttribute('aria-label', label);
      button.setAttribute('aria-pressed', 'false');
      return button;
    };
    const wrap = askEl('div', null, 'ask-feedback');
    wrap.setAttribute('role', 'group');
    wrap.setAttribute('aria-label', '這輪回答的回饋');
    const up = rateButton('👍', '這輪回答有幫助');
    const down = rateButton('👎', '這輪回答有問題');
    const status = askEl('span');
    status.setAttribute('role', 'status');
    status.setAttribute('aria-live', 'polite');

    const form = askEl('form');
    form.hidden = true;
    const fieldset = askEl('fieldset');
    fieldset.append(askEl('legend', '哪裡有問題？（選填）'));
    const boxes = ASK_FEEDBACK_REASONS.map(([code, label]) => {
      const box = askEl('input');
      box.type = 'checkbox';
      box.value = code;
      const row = askEl('label');
      row.append(box, ` ${label}`);
      fieldset.append(row);
      return box;
    });
    const textarea = askEl('textarea');
    textarea.maxLength = 500;
    textarea.rows = 2;
    textarea.placeholder = '選填，最多 500 字，請勿填寫個資';
    const note = askEl('label', '其他說明 ');
    note.append(textarea);
    const submit = askEl('button', '送出原因');
    submit.type = 'submit';
    form.append(fieldset, note, submit);
    wrap.append(up, down, status, form);
    const controls = [up, down, submit];

    up.addEventListener('click', async () => {
      const saved = await askPostFeedback(data, { rating: 'up' }, controls, status);
      if (!saved) return;
      up.setAttribute('aria-pressed', 'true');
      down.setAttribute('aria-pressed', 'false');
      form.hidden = true;
      for (const box of boxes) box.checked = false;
      textarea.value = '';
      status.textContent = '已記錄，謝謝。';
    });

    down.addEventListener('click', async () => {
      if (down.getAttribute('aria-pressed') === 'true') {  // already 👎: reopen the form, keep the saved reasons
        form.hidden = false;
        return;
      }
      const saved = await askPostFeedback(data, { rating: 'down' }, controls, status);
      if (!saved) return;
      up.setAttribute('aria-pressed', 'false');
      down.setAttribute('aria-pressed', 'true');
      form.hidden = false;
      status.textContent = '已記錄，可補充原因。';
    });

    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      const reasons = boxes.filter((box) => box.checked).map((box) => box.value);
      const payload = { rating: 'down', reasons, comment: textarea.value };
      const saved = await askPostFeedback(data, payload, controls, status);
      if (!saved) return;
      form.hidden = true;
      status.textContent = '已記錄原因，謝謝。';
    });
    return wrap;
  }

  // ---- one turn ----

  function askEntry(data, question) {
    const li = askEl('li');
    li.append(askEl('p', `第 ${data.turn} 輪：${question}`, 'ask-question'));
    li.append(askEl('p', data.answer, 'ask-answer'));
    const changed = data.changed || [];
    if (changed.length) {
      li.append(askEl('p', `本輪修改：${changed.map((field) => ASK_FIELD_NAMES[field] || field).join('、')}`,
        'ask-changed'));
    }
    const chart = askChart(data.chart);
    if (chart) li.append(chart);
    li.append(askFeedback(data));
    li.append(askEvidence(data.evidence));
    return li;
  }

  // ---- suggested questions: one group that moves under the latest answer ----

  function askOffer(texts, label) {
    askNextLabel.textContent = label;
    askNextButtons.replaceChildren(...texts.map((text) => {
      const button = askEl('button', text);
      button.type = 'button';
      button.addEventListener('click', () => askSend(text));
      return button;
    }));
    askNext.hidden = !texts.length;
  }

  function askBusy(busy) {
    for (const button of [askSubmit, ...askNextButtons.children]) button.disabled = busy;
  }

  // The answer is already shown, so a failure here only means no buttons.
  async function askSuggest(data) {
    let texts = [];
    try {
      const response = await fetch('/api/suggestions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ thread_id: data.thread_id, turn: data.turn }),
        cache: 'no-store',
      });
      if (response.ok) texts = (await response.json()).suggestions ?? [];
    } catch { /* no buttons */ }
    if (askLatest !== data) return;   // a newer answer or a new conversation
    askOffer(texts, '你可以接著問：');
    if (askRequest) askBusy(true);
  }

  // ---- sending ----

  async function askSend(suggested) {
    const point = window.pinInvestigation?.pin();
    if (!point) {
      askStatus.textContent = '請先在地圖落釘，再提問。';
      return;
    }
    const question = suggested ?? askInput.value.trim();
    if (!question) {
      askStatus.textContent = '請輸入問題。';
      return;
    }
    const controller = new AbortController();
    askRequest = controller;
    askBusy(true);
    askStatus.textContent = '正在查詢…';
    let data = null;
    try {
      const response = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          thread_id: askThreadId,
          question,
          longitude: point.lng,
          latitude: point.lat,
        }),
        cache: 'no-store',
        signal: controller.signal,
      });
      const body = await response.json().catch(() => ({}));
      if (controller.signal.aborted) return;
      if (!response.ok) {
        askStatus.textContent = typeof body.detail === 'string' ? body.detail : '無法取得答案。';
        return;
      }
      data = body;
    } catch (error) {
      if (error.name !== 'AbortError' && !controller.signal.aborted) {
        askStatus.textContent = '無法連線到問答服務。';
      }
    } finally {
      if (askRequest === controller) {
        askRequest = null;
        askBusy(false);
      }
    }
    if (!data) return;
    askThreadId = data.thread_id;
    if (askInput.value.trim() === question) askInput.value = '';
    askStatus.textContent = '';
    const entry = askEntry(data, question);
    askLatest = data;
    askOffer([]);
    entry.append(askNext);
    askLog.prepend(entry);
    if (suggested) {   // the pressed button is gone, and the new answer is above it
      entry.tabIndex = -1;
      entry.focus({ preventScroll: true });
      entry.scrollIntoView({ block: 'start' });   // focus alone may stop with the top of a tall answer cut off
    }
    await askSuggest(data);
  }

  askForm.addEventListener('submit', (event) => {
    event.preventDefault();
    return askSend();
  });

  // Enter submits; Shift+Enter inserts a newline; Enter while an IME is composing is left alone.
  askInput.addEventListener('keydown', (event) => {
    if (event.key !== 'Enter' || event.shiftKey || event.isComposing || event.keyCode === 229) return;
    event.preventDefault();
    if (!askSubmit.disabled) askForm.requestSubmit();
  });

  askReset.addEventListener('click', () => {
    askRequest?.abort();
    askRequest = null;
    askThreadId = null;
    askLatest = null;
    askLog.before(askNext);
    askLog.replaceChildren();
    askOffer(askStarters, '你可以這樣問：');
    askBusy(false);
    askStatus.textContent = '';
  });
  askOffer(askStarters, '你可以這樣問：');
})();
