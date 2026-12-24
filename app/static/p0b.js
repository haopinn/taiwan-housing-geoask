const EMPTY = { type: 'FeatureCollection', features: [] };
const CIRCLE_MAX_ZOOM = 15; // from zoom 13 each circle is one 500 m cell, drawn at the centre of the cell
const TAIWAN = [[119.2, 21.8], [122.1, 25.4]];
const mapNode = document.querySelector('#map');
const statusNode = document.querySelector('#map-status');
const layerControls = document.querySelector('#map-layers');
const compact = window.matchMedia('(max-width: 48rem)').matches;
const taiwanView = {
  padding: compact
    ? { top: Math.min(340, window.innerHeight * 0.4), right: 32, bottom: 72, left: 32 }
    : { top: 64, right: 24, bottom: 40, left: 282 },
  maxZoom: 9,
};

let latestPoints = EMPTY;
let latestCells = EMPTY;
let map = null;

function mapUnavailable(message) {
  statusNode.textContent = message;
  mapNode.hidden = true;
  layerControls.hidden = true;
}

// The public overview carries the count of each 500 m cell; the private one carries every deal.
function applyOverview(overview) {
  const count = overview.count.toLocaleString('zh-Hant-TW');
  if ('cells' in overview) {
    latestCells = overview.cells;
    statusNode.textContent = overview.count ? `近 36 個月已定位成屋 ${count} 筆` : '目前沒有可顯示的成交筆數。';
  } else {
    latestPoints = overview.points;
    statusNode.textContent = overview.count ? `${count} 筆已定位成交` : '目前沒有已定位的成交點。';
  }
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
          transactions: { type: 'geojson', data: latestPoints, cluster: true, clusterRadius: 44, clusterMaxZoom: 17 },
          cells: { type: 'geojson', data: latestCells, cluster: true, clusterRadius: 44, clusterMaxZoom: CIRCLE_MAX_ZOOM - 1,
            clusterProperties: { n: ['+', ['get', 'n']] } },
        },
        layers: [
          { id: 'canvas', type: 'background', paint: { 'background-color': '#e7efe9' } },
          { id: 'basemap', source: 'basemap', type: 'raster' },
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
          { id: 'cell-circles', source: 'cells', type: 'circle', maxzoom: CIRCLE_MAX_ZOOM, paint: {
            'circle-color': ['step', ['get', 'n'], '#147967', 100, '#145c58', 1000, '#173d4a'],
            'circle-radius': ['step', ['get', 'n'], 14, 100, 19, 1000, 25],
            'circle-stroke-color': '#fff',
            'circle-stroke-width': 2,
          } },
          { id: 'cell-circle-count', source: 'cells', type: 'symbol', maxzoom: CIRCLE_MAX_ZOOM, layout: {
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
      const points = layerControls.querySelector('[value="transactions"]'); // the private page only
      const density = layerControls.querySelector('[value="density"]');
      const source = map.getSource('transactions');
      const cells = map.getSource('cells');
      const show = (layers, visible) => layers.forEach((layer) => {
        map.setLayoutProperty(layer, 'visibility', visible ? 'visible' : 'none');
      });
      const showPoints = () => show(['transactions'], points.checked);
      // A pin hides the public circles: near it they read as places where the deals are.
      const showCircles = () => show(['cell-circles', 'cell-circle-count'],
        density.checked && !window.pinInvestigation?.pin());
      const showDensity = () => {
        if (points) source.setClusterOptions({ cluster: density.checked });
        showCircles();
      };
      // The browser may restore unticked boxes on reload.
      if (points && !points.checked) showPoints();
      if (!density.checked) showDensity();
      points?.addEventListener('change', showPoints);
      density.addEventListener('change', showDensity);
      document.addEventListener('pinchange', showCircles);
      window.transactionDeals?.attach(map);
      window.pinInvestigation?.attach(map);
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
          map.easeTo({ center: circle.geometry.coordinates, zoom: CIRCLE_MAX_ZOOM });
          return;
        }
        try {
          const zoom = await cells.getClusterExpansionZoom(circle.properties.cluster_id);
          map.easeTo({ center: circle.geometry.coordinates, zoom });
        } catch {
          // A zoom or layer change can discard a cluster during lookup.
        }
      });
      for (const layer of ['clusters', 'transactions', 'cell-circles']) {
        map.on('mouseenter', layer, () => { map.getCanvas().style.cursor = 'pointer'; });
        map.on('mouseleave', layer, () => {
          map.getCanvas().style.cursor = window.pinInvestigation?.isActive() ? 'crosshair' : '';
        });
      }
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

start();
