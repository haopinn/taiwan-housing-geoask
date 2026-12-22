// The pin: one draggable marker. Placing it shows the yearly history within 1 km at once, and p0b-ask.js reads its
// position through pinInvestigation.pin().
const PIN_EMPTY = { type: 'FeatureCollection', features: [] };
const PIN_HINT = '點地圖放置圖釘。';
const toggleButton = document.querySelector('#pin-toggle');
const pinPanel = document.querySelector('#pin-panel');
const pinStatus = document.querySelector('#pin-status');
const pinClear = document.querySelector('#pin-clear');
const pinOverview = document.querySelector('#pin-overview');
const pinSummary = document.querySelector('#pin-summary');
const pinYears = document.querySelector('#pin-years');
const pinChart = document.querySelector('#pin-chart');

let pinMap = null;
let pinOn = false;
let pinMarker = null;
let pinLngLat = null;
let pinRequest = null;
let chartYears = [];
let chartPresale = [];

function pinText(value) {
  return Number(value).toLocaleString('zh-Hant-TW', { maximumFractionDigits: 20 });
}

function intervalText(row) {
  return row.lower == null ? '—' : `${pinText(row.lower)}–${pinText(row.upper)}`;
}

function renderYears(rows, presale) {
  pinYears.replaceChildren(...rows.map((row, index) => {
    const tr = document.createElement('tr');
    const sale = presale[index] || {};
    const cells = [String(row.year), pinText(row.n), pinText(row.sites),
      row.mean == null ? '—' : pinText(row.mean), intervalText(row),
      pinText(sale.n ?? 0), sale.mean == null ? '—' : pinText(sale.mean)];
    cells.forEach((text, index) => {
      const cell = document.createElement(index === 0 ? 'th' : 'td');
      if (index === 0) cell.scope = 'row';
      cell.textContent = text;
      tr.append(cell);
    });
    return tr;
  }));
}

// Canvas chart: year index on x, 萬元/坪 on y. Gaps break the mean line and the band; presale is a dashed line.
function drawChart(years, presale) {
  const ctx = pinChart.getContext('2d');
  const w = pinChart.clientWidth;
  const h = pinChart.clientHeight;
  if (w === 0 || h === 0) return;
  const pixelRatio = window.devicePixelRatio || 1;
  pinChart.width = Math.round(w * pixelRatio);
  pinChart.height = Math.round(h * pixelRatio);
  ctx.scale(pixelRatio, pixelRatio);
  const hasPresale = presale.some((q) => q.n > 0);
  const pad = { l: 40, r: 29, t: hasPresale ? 28 : 14, b: 35 };
  ctx.clearRect(0, 0, w, h);
  ctx.font = '12px sans-serif';
  const values = [...years.flatMap((q) => [q.lower, q.upper, q.mean]), ...presale.map((q) => q.mean)]
    .filter((v) => v != null);
  if (!years.length || !values.length) {
    ctx.fillStyle = '#19382e';
    ctx.fillText('沒有可繪製的年度資料。', pad.l, h / 2);
    return;
  }
  let lo = Math.min(...values);
  let hi = Math.max(...values);
  if (hi === lo) { lo -= 1; hi += 1; }
  const n = years.length;
  const plotW = w - pad.l - pad.r;
  const plotH = h - pad.t - pad.b;
  const lastIndex = n - 1;
  const xAt = (i) => pad.l + (lastIndex ? (i * plotW) / lastIndex : plotW / 2);
  const yAt = (v) => pad.t + ((hi - v) * plotH) / (hi - lo);

  ctx.strokeStyle = '#8a9a92';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, h - pad.b);
  ctx.lineTo(w - pad.r, h - pad.b);
  ctx.stroke();
  ctx.fillStyle = '#19382e';
  ctx.textAlign = 'right';
  ctx.fillText(pinText(hi), pad.l - 6, pad.t + 10);
  ctx.fillText(pinText(lo), pad.l - 6, h - pad.b);
  ctx.textAlign = 'center';
  const step = Math.max(1, Math.ceil(40 * lastIndex / plotW));
  years.forEach((row, i) => {
    if (i === lastIndex || (i % step === 0 && xAt(lastIndex) - xAt(i) > 37)) {
      ctx.fillText(String(row.year), xAt(i), h - pad.b + 16);
    }
  });
  ctx.textAlign = 'left';
  ctx.fillText('萬元/坪', pad.l + 4, pad.t + 10);
  if (hasPresale) {
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#8b4326';
    ctx.beginPath();
    ctx.moveTo(pad.l, 10);
    ctx.lineTo(pad.l + 18, 10);
    ctx.stroke();
    ctx.fillStyle = '#19382e';
    ctx.fillText('成屋', pad.l + 22, 14);
    ctx.strokeStyle = '#6a4c93';
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.l + 64, 10);
    ctx.lineTo(pad.l + 82, 10);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#19382e';
    ctx.fillText('預售屋', pad.l + 86, 14);
  }

  // Lowest-to-highest price band: one filled polygon per run of consecutive years that have one.
  ctx.fillStyle = 'rgba(20, 121, 103, 0.18)';
  let start = -1;
  for (let i = 0; i <= n; i += 1) {
    const ok = i < n && years[i].lower != null;
    if (ok && start < 0) start = i;
    if (!ok && start >= 0) {
      if (i === start + 1) {
        const upper = yAt(years[start].upper);
        ctx.fillRect(xAt(start) - 4, upper, 8, Math.max(1, yAt(years[start].lower) - upper));
      } else {
        ctx.beginPath();
        for (let j = start; j < i; j += 1) ctx.lineTo(xAt(j), yAt(years[j].upper));
        for (let j = i - 1; j >= start; j -= 1) ctx.lineTo(xAt(j), yAt(years[j].lower));
        ctx.closePath();
        ctx.fill();
      }
      start = -1;
    }
  }

  // Mean path: segments break where a year has no qualifying data.
  const drawMeans = (rows, color, dash) => {
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 2;
    ctx.setLineDash(dash);
    ctx.beginPath();
    let drawing = false;
    rows.forEach((q, i) => {
      if (q.mean == null) { drawing = false; return; }
      if (drawing) ctx.lineTo(xAt(i), yAt(q.mean));
      else ctx.moveTo(xAt(i), yAt(q.mean));
      drawing = true;
    });
    ctx.stroke();
    ctx.setLineDash([]);
    rows.forEach((q, i) => {
      if (q.mean == null) return;
      ctx.beginPath();
      ctx.arc(xAt(i), yAt(q.mean), 2.5, 0, 2 * Math.PI);
      ctx.fill();
    });
  };
  drawMeans(years, '#8b4326', []);
  drawMeans(presale, '#6a4c93', [5, 4]);
}

function showOverview(data) {
  pinMap.getSource('pin-points').setData(data?.points ?? PIN_EMPTY);
  pinMap.getSource('pin-range').setData(data?.range ?? PIN_EMPTY);
  chartYears = data?.years ?? [];
  chartPresale = data?.presale?.years ?? [];
  renderYears(chartYears, chartPresale);
  drawChart(chartYears, chartPresale);
}

function homeSummaryText(data) {
  if (data.status === 'outside') return '圖釘不在臺灣本島的村里範圍內，沒有成交資料。';
  if (!data.n) return '1 公里內沒有已定位的成屋成交。';
  const few = data.sites < 20 ? '位置不足 20 處，僅供參考。' : '';
  return `1 公里內已定位成屋成交 ${pinText(data.n)} 筆（${pinText(data.sites)} 處位置），含公寓、華廈和住宅大樓。`
    + few + (data.latest_trade_date ? `成屋成交至 ${latestMonth(data.latest_trade_date)}。` : '');
}

function latestMonth(day) {
  const [year, month] = day.split('-');
  return `${year} 年 ${Number(month)} 月`;
}

function summaryText(data) {
  const home = homeSummaryText(data);
  if (!(data.presale?.n > 0)) return home;
  const until = data.presale.latest_trade_date; // the public site leaves it out under 5 deals
  return `${home}另有預售屋 ${pinText(data.presale.n)} 筆${until ? `，預售簽約至 ${latestMonth(until)}` : ''}。`;
}

// Runs whenever the pin lands somewhere. A newer pin cancels the older request.
async function loadOverview() {
  pinRequest?.abort();
  const controller = new AbortController();
  pinRequest = controller;
  showOverview(null);
  pinOverview.hidden = false;
  pinSummary.textContent = '正在查詢 1 公里內的成交…';
  try {
    const response = await fetch('/api/pin-overview', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ longitude: pinLngLat.lng, latitude: pinLngLat.lat }),
      cache: 'no-store',
      signal: controller.signal,
    });
    const data = await response.json().catch(() => ({}));
    if (pinRequest !== controller) return;
    if (!response.ok) {
      pinSummary.textContent = typeof data.detail === 'string' ? data.detail : '無法取得落釘摘要。';
      return;
    }
    pinSummary.textContent = summaryText(data);
    if (data.status === 'ok') showOverview(data);
  } catch (error) {
    if (error.name !== 'AbortError' && pinRequest === controller) pinSummary.textContent = '無法連線到查詢服務。';
  } finally {
    if (pinRequest === controller) pinRequest = null;
  }
}

function placeMarker(lngLat) {
  pinLngLat = lngLat.wrap();
  if (!pinMarker) {
    const element = document.createElement('div');
    element.className = 'investigation-marker';
    element.setAttribute('role', 'img');
    element.setAttribute('aria-label', '落釘調查點');
    pinMarker = new maplibregl.Marker({ element, draggable: true }).setLngLat(pinLngLat).addTo(pinMap);
    pinMarker.on('dragend', () => {
      pinLngLat = pinMarker.getLngLat().wrap();
      loadOverview();
    });
  } else {
    pinMarker.setLngLat(pinLngLat);
  }
  pinStatus.textContent = '';
  loadOverview();
}

function removeMarker() {
  pinMarker?.remove();
  pinMarker = null;
  pinLngLat = null;
  pinStatus.textContent = PIN_HINT;
  pinRequest?.abort();
  pinRequest = null;
  showOverview(null);
  pinOverview.hidden = true;
}

function setPinOn(on) {
  pinOn = on;
  toggleButton.setAttribute('aria-pressed', String(on));
  pinPanel.hidden = !on;
  document.body.classList.toggle('pin-on', on);
  pinMap?.getCanvas().style.setProperty('cursor', on ? 'crosshair' : '');
  if (!on || !pinLngLat) removeMarker();
}

window.pinInvestigation = {
  isActive: () => pinOn,
  pin: () => pinLngLat,
  attach(map) {
    pinMap = map;
    map.addSource('pin-points', { type: 'geojson', data: PIN_EMPTY });
    map.addSource('pin-range', { type: 'geojson', data: PIN_EMPTY });
    map.addLayer({ id: 'pin-range-line', source: 'pin-range', type: 'line', paint: {
      'line-color': '#1f5f9e', 'line-width': 2, 'line-dasharray': [3, 2],
    } });
    map.addLayer({ id: 'pin-points', source: 'pin-points', type: 'circle', paint: {
      'circle-radius': ['interpolate', ['linear'], ['get', 'n'], 1, 5, 10, 12],
      'circle-color': '#1f5f9e',
      'circle-opacity': 0.55,
      'circle-stroke-color': '#fff',
      'circle-stroke-width': 0.8,
    } });
    map.on('click', (event) => {
      // A click on a transaction dot opens its details instead (p0b-deals.js).
      if (pinOn && !map.queryRenderedFeatures(event.point, { layers: ['transactions'] }).length) placeMarker(event.lngLat);
    });
    // Keyboard users cannot click the map: Enter on the focused map drops the pin at its centre.
    map.getCanvas().addEventListener('keydown', (event) => {
      if (pinOn && event.key === 'Enter') placeMarker(map.getCenter());
    });
    toggleButton.disabled = false;
  },
};

toggleButton.addEventListener('click', () => setPinOn(!pinOn));
pinClear.addEventListener('click', removeMarker);
new ResizeObserver(() => drawChart(chartYears, chartPresale)).observe(pinChart);
