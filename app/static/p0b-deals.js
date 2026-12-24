// Hover a transaction dot for a short summary; click it for every deal at that spot. Dots carry no data of their
// own, so both ask the server about the dot's coordinate.
(() => {
  const DOTS = 'transactions';
  const HOVER_MS = 150;
  let last = { key: null, reply: null }; // the dot asked about most recently, so hover then click asks once

  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  function load([longitude, latitude]) {
    const key = `${longitude},${latitude}`;
    if (last.key === key) return last.reply;
    const reply = fetch('/api/deals', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ longitude, latitude }),
      cache: 'no-store',
    }).then(async (response) => {
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : '無法取得成交明細。');
      return data;
    });
    last = { key, reply };
    reply.catch(() => { if (last.reply === reply) last = { key: null, reply: null }; });
    return reply;
  }

  const price = (deal) => [deal.total, deal.unit].filter(Boolean).join('，');

  function summary(data) {
    const box = element('div', null, 'deal-hover');
    if (!data.n) {
      box.append(element('p', '這個位置目前沒有成交。'));
      return box;
    }
    box.append(element('strong', `${data.n} 筆成交`));
    box.append(element('p', `最近 ${data.deals[0].date ?? '日期不明'}：${price(data.deals[0])}`));
    box.append(element('p', '點一下看明細', 'deal-hint'));
    return box;
  }

  function details(data) {
    const box = element('section', null, 'deal-popup');
    box.append(element('h2', data.n ? `此位置 ${data.n} 筆成交` : '這個位置目前沒有成交'));
    data.deals.forEach((deal, index) => {
      const entry = element('details');
      entry.open = index === 0;
      entry.append(element('summary', `${deal.date ?? '日期不明'}　${price(deal)}`));
      const list = element('dl');
      for (const [label, value] of deal.items) list.append(element('dt', label), element('dd', value));
      entry.append(list);
      box.append(entry);
    });
    if (data.n) box.append(element('p', '內政部實價登錄，僅含不附車位的房地交易。', 'deal-hint'));
    return box;
  }

  function attach(map) {
    const hover = new maplibregl.Popup({ closeButton: false, closeOnClick: false, offset: 8 });
    // Closed by hand below: closeOnClick would also close the details just opened by clicking another dot.
    const opened = new maplibregl.Popup({ maxWidth: '330px', offset: 8, closeOnClick: false });
    let hoverKey = null;
    let hoverTimer = null;
    let openedKey = null;

    function endHover() {
      clearTimeout(hoverTimer);
      hoverKey = null;
      hover.remove();
    }

    // An open side panel lies over the map, so slide the map until the details are clear of it.
    function clearOfPanel() {
      const panel = document.querySelector('#pin-panel');
      if (!panel.getClientRects().length) return;
      const wall = panel.getBoundingClientRect();
      const box = opened.getElement().getBoundingClientRect();
      if (box.right <= wall.left || box.bottom <= wall.top) return;
      map.panBy(compact ? [0, box.bottom - wall.top + 8] : [box.right - wall.left + 8, 0]);
    }

    map.on('mousemove', DOTS, (event) => {
      const place = event.features[0].geometry.coordinates;
      const key = String(place);
      if (key === hoverKey) return;
      endHover();
      hoverKey = key;
      if (key === openedKey && opened.isOpen()) return;
      hoverTimer = setTimeout(async () => {
        try {
          const data = await load(place);
          if (hoverKey === key) hover.setLngLat(place).setDOMContent(summary(data)).addTo(map);
        } catch {
          // A failed hover stays quiet; clicking shows the reason.
        }
      }, HOVER_MS);
    });
    map.on('mouseleave', DOTS, endHover);

    map.on('click', (event) => {
      if (!map.queryRenderedFeatures(event.point, { layers: [DOTS] }).length) opened.remove();
    });
    map.on('click', DOTS, async (event) => {
      const place = event.features[0].geometry.coordinates;
      const key = String(place);
      endHover();
      hoverKey = key;
      openedKey = key;
      opened.setLngLat(place).setDOMContent(element('p', '正在載入成交明細…')).addTo(map);
      let content;
      try {
        content = details(await load(place));
      } catch (error) {
        content = element('p', error instanceof TypeError ? '無法連線到查詢服務。' : error.message);
      }
      if (openedKey !== key || !opened.isOpen()) return;
      opened.setDOMContent(content);
      clearOfPanel();
    });
  }

  window.transactionDeals = { attach };
})();
