const EMPTY = { type: 'FeatureCollection', features: [] };
const POLYGON_MIN_ZOOM = 11;
const TAIWAN = [[119.2, 21.8], [122.1, 25.4]];
const mapNode = document.querySelector('#map');
const statusNode = document.querySelector('#map-status');
const layerControls = document.querySelector('#map-layers');
const hint = document.querySelector('#hint');
const panel = document.querySelector('#village');
const titleNode = document.querySelector('#village-title');
const annualBody = document.querySelector('#annual-body');
const answer = document.querySelector('#answer');
const clearButton = document.querySelector('#clear-selection');
const villagePicker = document.querySelector('#village-picker');
const questionButtons = Array.from(document.querySelectorAll('button[data-question]'));
const compact = window.matchMedia('(max-width: 48rem)').matches;
const taiwanView = {
  padding: compact
    ? { top: 178, right: 32, bottom: 72, left: 32 }
    : { top: 64, right: 24, bottom: 40, left: 282 },
  maxZoom: 9,
};

let latestPoints = EMPTY;
let latestCells = EMPTY;
let latestCentres = EMPTY;
let cellMode = false;
let cellPopup = null;
let nationalCount = 0;
let map = null;
let version = 0;
let current = null;
let villageRequest = null;
let scopeRequest = null;
let chatRequest = null;
let overviewRequest = null;

function mapUnavailable(message) {
  statusNode.textContent = message;
  mapNode.hidden = true;
  layerControls.hidden = true;
  villagePicker.hidden = true;
}

function medianText(value) {
  return value.toLocaleString('zh-Hant-TW', { maximumFractionDigits: 20 });
}

function annualText(row) {
  if (row.n === 0) return '無已定位成交';
  return row.ping_wan ?? '樣本不足';
}

function renderAnnual(rows) {
  annualBody.replaceChildren(...rows.map((row) => {
    const tr = document.createElement('tr');
    const year = document.createElement('th');
    year.scope = 'row';
    year.textContent = String(row.year);
    const n = document.createElement('td');
    n.textContent = String(row.n);
    const median = document.createElement('td');
    median.textContent = annualText(row);
    tr.append(year, n, median);
    return tr;
  }));
}

function highlight(code) {
  if (!map) return;
  const filter = ['==', ['get', 'village_code'], code ?? ''];
  map.setFilter('village-selected', filter);
  map.setFilter('village-selected-line', filter);
}

function showNational() {
  if (cellMode) {
    statusNode.textContent = nationalCount
      ? `近 36 個月 ${medianText(nationalCount)} 筆成交（少於 5 筆的方格不計）`
      : '目前沒有可顯示的成交方格。';
    return;
  }
  statusNode.textContent = nationalCount
    ? `${medianText(nationalCount)} 筆已定位成交`
    : '目前沒有已定位的成交點。';
}

function setPoints(points) {
  latestPoints = points;
  map?.getSource('transactions')?.setData(points);
}

function setCells(cells, centres) {
  latestCells = cells;
  latestCentres = centres;
  map?.getSource('cells')?.setData(cells);
  map?.getSource('cell-centres')?.setData(centres);
}

// One centre per cell, carrying its count; the map clusters these, so the polygons stay untouched.
const cellCentres = (cells) => ({
  type: 'FeatureCollection',
  features: cells.features.map(({ properties: { n, lon, lat } }) => ({
    type: 'Feature',
    properties: { n },
    geometry: { type: 'Point', coordinates: [lon, lat] },
  })),
});

// Replaces the nationwide data only; the viewport, layers and selection state are kept.
function applyOverview(overview) {
  nationalCount = overview.count;
  cellMode = 'cells' in overview;
  if (cellMode) {
    setPoints(EMPTY);
    setCells(overview.cells, cellCentres(overview.cells));
  } else {
    setPoints(overview.points);
    setCells(EMPTY, EMPTY);
  }
  if (!current && !scopeRequest) showNational();
}

async function refreshOverview() {
  overviewRequest?.abort();
  const controller = new AbortController();
  overviewRequest = controller;
  try {
    const response = await fetch('/api/overview', { cache: 'no-store', signal: controller.signal });
    if (!response.ok) throw new Error('overview unavailable');
    applyOverview(await response.json());
  } catch (error) {
    if (error.name !== 'AbortError' && !current && !scopeRequest) {
      statusNode.textContent = '無法更新成交點，地圖顯示先前資料。';
    }
  } finally {
    if (overviewRequest === controller) overviewRequest = null;
  }
}

function clearSelection() {
  const wasSelecting = current || scopeRequest;
  version += 1;
  scopeRequest?.abort();
  chatRequest?.abort();
  scopeRequest = null;
  chatRequest = null;
  current = null;
  panel.hidden = true;
  titleNode.textContent = '';
  annualBody.replaceChildren();
  answer.textContent = '';
  questionButtons.forEach((button) => button.removeAttribute('aria-disabled'));
  highlight(null);
  villagePicker.value = '';
  showNational();
  if (wasSelecting) {
    refreshOverview();
    map?.fitBounds(TAIWAN, taiwanView);
  }
}

// One result updates the village panel and the selection state together.
function renderScope(code, data) {
  current = { code };
  titleNode.textContent = `${data.village.county}${data.village.town}${data.village.name}`;
  statusNode.textContent = `本里 ${medianText(data.located)} 筆已定位成交`;
  renderAnnual(data.annual);
  questionButtons.forEach((button) => { button.disabled = false; });
}

async function selectVillage(code) {
  version += 1;
  const token = version;
  scopeRequest?.abort();
  chatRequest?.abort();
  chatRequest = null;
  const controller = new AbortController();
  scopeRequest = controller;
  current = null;
  panel.hidden = false;
  titleNode.textContent = '載入中…';
  statusNode.textContent = '正在載入村里成交…';
  annualBody.replaceChildren();
  answer.textContent = '';
  questionButtons.forEach((button) => { button.disabled = true; });
  villagePicker.value = code;
  highlight(code);
  try {
    const params = new URLSearchParams({ village_code: code });
    const response = await fetch(`/api/scope?${params}`, { cache: 'no-store', signal: controller.signal });
    const data = await response.json();
    if (token !== version) return;
    if (!response.ok) {
      titleNode.textContent = typeof data.detail === 'string' ? data.detail : '無法載入村里。';
      return;
    }
    renderScope(code, data);
  } catch (error) {
    if (error.name !== 'AbortError' && token === version) titleNode.textContent = '無法載入村里。';
  } finally {
    if (scopeRequest === controller) scopeRequest = null;
  }
}

async function ask(questionId) {
  if (!current || chatRequest) return;
  const token = version;
  const code = current.code;
  const controller = new AbortController();
  chatRequest = controller;
  answer.textContent = '正在查詢…';
  questionButtons.forEach((button) => button.setAttribute('aria-disabled', 'true'));
  try {
    const response = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ village_code: code, question_id: questionId }),
      signal: controller.signal,
    });
    const result = await response.json();
    if (token !== version) return;
    if (!response.ok) {
      answer.textContent = typeof result.detail === 'string' ? result.detail : '無法取得答案。';
      return;
    }
    statusNode.textContent = `本里 ${medianText(result.scope.located)} 筆已定位成交`;
    renderAnnual(result.scope.annual);
    answer.textContent = result.answer;
  } catch (error) {
    if (error.name !== 'AbortError' && token === version) answer.textContent = '無法連線到問答服務。';
  } finally {
    if (chatRequest === controller) chatRequest = null;
    if (!chatRequest) questionButtons.forEach((button) => button.removeAttribute('aria-disabled'));
  }
}

function showVillages(data) {
  map.getSource('villages').setData(data);
  const choices = data.features.map(({ properties: { county, town, name, village_code: code } }) =>
    new Option(`${county}${town}${name}`, code));
  choices.sort((a, b) => a.text.localeCompare(b.text, 'zh-Hant-TW'));
  villagePicker.replaceChildren(new Option('選擇村里', ''), ...choices);
  villagePicker.value = current?.code ?? '';
  villagePicker.hidden = choices.length === 0;
}

async function refreshVillages() {
  if (!map) return;
  villageRequest?.abort();
  villageRequest = null;
  if (map.getZoom() < POLYGON_MIN_ZOOM) {
    showVillages(EMPTY);
    return;
  }
  const bounds = map.getBounds();
  const params = new URLSearchParams({
    west: bounds.getWest(), south: bounds.getSouth(), east: bounds.getEast(), north: bounds.getNorth(),
  });
  const controller = new AbortController();
  villageRequest = controller;
  try {
    const response = await fetch(`/api/villages?${params}`, { cache: 'no-store', signal: controller.signal });
    const data = response.ok ? await response.json() : EMPTY;
    if (villageRequest === controller) showVillages(data);
  } catch (error) {
    if (error.name !== 'AbortError' && villageRequest === controller) showVillages(EMPTY);
  } finally {
    if (villageRequest === controller) villageRequest = null;
  }
}

function cellPopupContent({ n, median }) {
  const box = document.createElement('div');
  box.className = 'cell-popup';
  for (const text of [`此方格 ${n} 筆成交`, `中位數 ${medianText(median)} 萬元/坪`, '近 36 個月，500 公尺方格。歷史描述，非鑑價。']) {
    const line = document.createElement('p');
    line.textContent = text;
    box.append(line);
  }
  return box;
}

function buildMap() {
  try {
    map = new maplibregl.Map({
      container: mapNode,
      attributionControl: { compact: false },
      bounds: TAIWAN,
      fitBoundsOptions: taiwanView,
      fadeDuration: 0,
      style: {
        version: 8,
        sources: {
          basemap: {
            type: 'raster',
            tiles: ['https://tile.openstreetmap.org/{z}/{x}/{y}.png'],
            tileSize: 256,
            maxzoom: 19,
            attribution: '© <a href="https://www.openstreetmap.org/copyright" rel="noreferrer">OpenStreetMap</a> contributors',
          },
          villages: { type: 'geojson', data: EMPTY },
          transactions: { type: 'geojson', data: latestPoints, cluster: true, clusterRadius: 44, clusterMaxZoom: 17 },
          cells: { type: 'geojson', data: latestCells },
          'cell-centres': { type: 'geojson', data: latestCentres, cluster: true, clusterRadius: 44, clusterMaxZoom: 11,
            clusterProperties: { n: ['+', ['get', 'n']] } },
        },
        layers: [
          { id: 'canvas', type: 'background', paint: { 'background-color': '#e7efe9' } },
          { id: 'basemap', source: 'basemap', type: 'raster' },
          { id: 'village-fill', source: 'villages', type: 'fill', paint: {
            'fill-color': '#285d4f', 'fill-opacity': 0.08,
          } },
          { id: 'village-line', source: 'villages', type: 'line', paint: {
            'line-color': '#285d4f', 'line-width': 1,
          } },
          { id: 'cell-fill', source: 'cells', type: 'fill', minzoom: 12, paint: {
            'fill-color': ['step', ['get', 'median'], '#b9aef2', 15, '#9a86ea', 20, '#7a5fe0', 25, '#5b3cc0', 40, '#3a2382'],
            'fill-opacity': 0.6,
          } },
          { id: 'cell-line', source: 'cells', type: 'line', minzoom: 12, paint: {
            'line-color': '#fff', 'line-width': 1,
          } },
          { id: 'village-selected', source: 'villages', type: 'fill', filter: ['==', ['get', 'village_code'], ''], paint: {
            'fill-color': '#b8571f', 'fill-opacity': 0.3,
          } },
          { id: 'village-selected-line', source: 'villages', type: 'line', filter: ['==', ['get', 'village_code'], ''], paint: {
            'line-color': '#b8571f', 'line-width': 2.5,
          } },
          { id: 'transactions', source: 'transactions', type: 'circle', filter: ['!', ['has', 'point_count']], paint: {
            'circle-radius': 4,
            'circle-color': '#8b4326',
            'circle-opacity': 0.9,
            'circle-stroke-color': '#fff',
            'circle-stroke-width': 0.65,
          } },
          { id: 'clusters', source: 'transactions', type: 'circle', filter: ['has', 'point_count'], paint: {
            'circle-color': ['step', ['get', 'point_count'], '#147967', 12, '#145c58', 35, '#173d4a'],
            'circle-radius': ['step', ['get', 'point_count'], 14, 12, 19, 35, 25, 100, 30],
            'circle-stroke-color': '#fff',
            'circle-stroke-width': 2,
          } },
          { id: 'cluster-count', source: 'transactions', type: 'symbol', filter: ['has', 'point_count'], layout: {
            'text-field': ['to-string', ['get', 'point_count']],
            'text-font': ['Arial Bold'],
            'text-size': 13,
            'text-allow-overlap': true,
            'text-ignore-placement': true,
          }, paint: { 'text-color': '#fff' } },
          { id: 'cell-circles', source: 'cell-centres', type: 'circle', maxzoom: 12, paint: {
            'circle-color': ['step', ['get', 'n'], '#147967', 100, '#145c58', 1000, '#173d4a'],
            'circle-radius': ['step', ['get', 'n'], 14, 100, 19, 1000, 25],
            'circle-stroke-color': '#fff',
            'circle-stroke-width': 2,
          } },
          { id: 'cell-circle-count', source: 'cell-centres', type: 'symbol', maxzoom: 12, layout: {
            'text-field': ['to-string', ['get', 'n']],
            'text-font': ['Arial Bold'],
            'text-size': 13,
            'text-allow-overlap': true,
            'text-ignore-placement': true,
          }, paint: { 'text-color': '#fff' } },
        ],
      },
    });
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), compact ? 'top-right' : 'bottom-left');
    map.once('load', () => {
      const points = layerControls.querySelector('[value="transactions"]');
      const density = layerControls.querySelector('[value="density"]');
      const densityKey = layerControls.querySelector('#density-key');
      const source = map.getSource('transactions');
      const centres = map.getSource('cell-centres');
      const cellKey = layerControls.querySelector('.cell-key');
      setPoints(latestPoints);
      setCells(latestCells, latestCentres);
      const showPoints = () => {
        const overlay = Boolean(window.backtestResiduals?.isActive());
        points.disabled = overlay;
        density.disabled = overlay;
        densityKey.hidden = overlay;
        if (cellKey) cellKey.hidden = overlay;
        villagePicker.disabled = overlay;
        hint.textContent = overlay ? '點選著色行政區查看誤差' : '放大後點選村里';
        map.setLayoutProperty('transactions', 'visibility', points.checked && !overlay ? 'visible' : 'none');
        for (const layer of ['clusters', 'cluster-count']) {
          map.setLayoutProperty(layer, 'visibility', overlay ? 'none' : 'visible');
        }
        for (const layer of ['cell-fill', 'cell-line']) {
          map.setLayoutProperty(layer, 'visibility', points.checked && !overlay ? 'visible' : 'none');
        }
        for (const layer of ['cell-circles', 'cell-circle-count']) {
          map.setLayoutProperty(layer, 'visibility', density.checked && !overlay ? 'visible' : 'none');
        }
      };
      const groupPoints = () => {
        source.setClusterOptions({ cluster: density.checked });
        showPoints();
      };
      showPoints();
      if (!density.checked) groupPoints();
      points.addEventListener('change', showPoints);
      density.addEventListener('change', groupPoints);
      window.transactionDeals?.attach(map);
      window.pinInvestigation?.attach(map);
      window.backtestResiduals?.attach(map, showPoints);
      map.on('click', 'clusters', async (event) => {
        if (window.pinInvestigation?.isActive()) return;
        const cluster = event.features?.[0];
        if (!cluster) return;
        try {
          const zoom = await source.getClusterExpansionZoom(cluster.properties.cluster_id);
          map.easeTo({ center: cluster.geometry.coordinates, zoom });
        } catch {
          // A zoom or layer change can discard a cluster during lookup.
        }
      });
      map.on('click', 'cell-circles', async (event) => {
        if (window.pinInvestigation?.isActive()) return;
        const circle = event.features?.[0];
        if (!circle) return;
        if (!('cluster_id' in circle.properties)) {
          map.easeTo({ center: circle.geometry.coordinates, zoom: 13 });
          return;
        }
        try {
          const zoom = await centres.getClusterExpansionZoom(circle.properties.cluster_id);
          map.easeTo({ center: circle.geometry.coordinates, zoom });
        } catch {
          // A zoom or layer change can discard a cluster during lookup.
        }
      });
      map.on('click', 'cell-fill', (event) => {
        if (window.pinInvestigation?.isActive() || window.backtestResiduals?.isActive()) return;
        const cell = event.features?.[0];
        if (!cell) return;
        cellPopup ??= new maplibregl.Popup({ maxWidth: '260px' });
        cellPopup.setLngLat(event.lngLat).setDOMContent(cellPopupContent(cell.properties));
        if (!cellPopup.isOpen()) cellPopup.addTo(map);
      });
      map.on('click', 'village-fill', (event) => {
        if (window.pinInvestigation?.isActive() || window.backtestResiduals?.isActive()) return;
        if (map.queryRenderedFeatures(event.point, { layers: ['clusters', 'transactions', 'cell-fill', 'cell-circles'] }).length) return;
        const code = event.features?.[0]?.properties?.village_code;
        if (typeof code === 'string') selectVillage(code);
      });
      for (const layer of ['clusters', 'village-fill', 'transactions', 'cell-fill', 'cell-circles']) {
        map.on('mouseenter', layer, () => { map.getCanvas().style.cursor = 'pointer'; });
        map.on('mouseleave', layer, () => {
          map.getCanvas().style.cursor = window.pinInvestigation?.isActive() ? 'crosshair' : '';
        });
      }
      map.on('moveend', refreshVillages);
      villagePicker.addEventListener('change', () => {
        if (villagePicker.value) selectVillage(villagePicker.value);
        else clearSelection();
      });
      refreshVillages();
      layerControls.hidden = false;
      mapNode.dataset.ready = 'true';
    });
    map.on('error', (event) => {
      if (event.sourceId === 'basemap') {
        statusNode.textContent = 'OpenStreetMap 底圖無法載入。';
      } else {
        mapUnavailable('無法載入地圖。');
      }
    });
  } catch {
    mapUnavailable('此瀏覽器無法顯示地圖。');
  }
}

async function start() {
  let data;
  try {
    const response = await fetch('/api/overview', { cache: 'no-store' });
    if (!response.ok) throw new Error('overview unavailable');
    data = await response.json();
  } catch {
    mapUnavailable('無法載入成交點。');
    return;
  }
  applyOverview(data);
  buildMap();
}

clearButton.addEventListener('click', clearSelection);
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && current) clearSelection();
});
for (const button of questionButtons) {
  button.addEventListener('click', () => ask(button.dataset.question));
}
start();
