'use strict';
const $ = (selector, root = document) => root.querySelector(selector);
const viewer = $('#viewer');
const content = $('.content');
const motion = matchMedia('(prefers-reduced-motion: reduce)');
const players = [];
const names = { chessboard: 'Checkerboard', red_brick: 'Red brick', cloud: 'Clouds' };
const scenes = [
  ['114', 'Maitreya', 'DTU'],
  ['man', 'Man', 'BlendedMVS'],
  ['hotdog', 'Hotdog', 'Blender'],
  ['chair', 'Chair', 'Blender'],
  ['egg', 'Egg', 'BlendedMVS'],
  ['106', 'Doves', 'DTU'],
  ['bear', 'Bear', 'BlendedMVS'],
  ['83', 'Figurine', 'DTU'],
  ['ficus', 'Ficus', 'Blender'],
  ['clock', 'Clock', 'BlendedMVS'],
  ['55', 'Rabbit', 'DTU'],
  ['lego', 'Lego', 'Blender'],
  ['dog', 'Dog', 'BlendedMVS'],
  ['mic', 'Mic', 'Blender'],
  ['69', 'Snowman', 'DTU'],
  ['97', 'Groceries', 'DTU'],
  ['110', 'Gold statue', 'DTU'],
  ['118', 'Angel', 'DTU'],
  ['122', 'Owl', 'DTU'],
];

// Sample a folded surface on a regular UV grid for the header.
for (const [side, svg] of [...document.querySelectorAll('.mesh')].entries()) {
  const point = (i, j) => {
    const x = i * 15,
      t = x / 110 + side * 0.58;
    const y = 148 + 50 * Math.sin(t - 0.8) + j * (7 + 3 * Math.cos(t)) + 19 * Math.sin(t * 2 + j / 10);
    return [x + j * 4, y];
  };
  const lines = [];
  for (let j = -9; j <= 9; j++) {
    for (let i = -4; i < 33; i++) {
      const [x, y] = point(i, j);
      lines.push('M' + x + ' ' + y + 'L' + point(i + 1, j));
      if (j < 9) lines.push('M' + x + ' ' + y + 'L' + point(i, j + 1));
      if ((i + j + 22) % 5 === 0) {
        const dot = document.createElementNS(svg.namespaceURI, 'circle');
        dot.setAttribute('cx', x);
        dot.setAttribute('cy', y);
        dot.setAttribute('r', (i + j) % 3 === 0 ? 3 : 1.7);
        dot.setAttribute('fill', '#a18be4');
        svg.append(dot);
      }
    }
  }
  const grid = document.createElementNS(svg.namespaceURI, 'path');
  grid.setAttribute('d', lines.join(' '));
  grid.setAttribute('fill', 'none');
  grid.setAttribute('stroke', '#cabcf5');
  grid.setAttribute('stroke-width', '.9');
  svg.prepend(grid);
}

function group(button) {
  const state = { running: !motion.matches, button };
  function refresh() {
    const label = state.running ? 'Pause' : 'Play';
    $('span', button).textContent = label;
    button.setAttribute('aria-label', label + ' animation');
    $('use', button).setAttribute('href', '#' + label.toLowerCase());
    update();
  }
  button.onclick = () => {
    state.running = !state.running;
    refresh();
  };
  motion.addEventListener('change', () => {
    state.running = !motion.matches;
    refresh();
  });
  state.pause = () => {
    state.running = false;
    refresh();
  };
  refresh();
  return state;
}

function update() {
  for (const p of players) {
    const active = !document.hidden && (viewer.open ? viewer.contains(p.node) : p.visible);
    if (active && p.state.running && !p.node.classList.contains('show-atlas')) {
      if (p.video.paused)
        p.video.play().catch((error) => {
          if (error.name === 'NotAllowedError') p.state.pause();
        });
    } else p.video.pause();
  }
}
const observer = new IntersectionObserver((entries) => {
  for (const entry of entries) {
    const p = players.find((item) => item.node === entry.target);
    p.visible = entry.isIntersecting;
    if (p.visible) p.loadPoster?.();
  }
  update();
});
document.addEventListener('visibilitychange', update);
function register(node, video, state, loadPoster) {
  players.push({ node, video, state, loadPoster, visible: false });
  observer.observe(node);
}

const comparisons = group($('.bar .toggle'));
const painting = group($('.painting .toggle'));
register($('.projection'), $('.projection video'), painting);
$('#paint').onclick = (event) => {
  const original = $('.projection').classList.toggle('original');
  $('#atlas').src = 'media/buddha-' + (original ? 'atlas' : 'painted') + '.jpg';
  $('#atlas').alt = original
    ? 'Original Maitreya Buddha texture atlas'
    : 'Maitreya Buddha texture atlas with an orange flower on the belly';
  event.currentTarget.textContent = original ? 'Show painting' : 'Show original';
  event.currentTarget.setAttribute('aria-pressed', String(!original));
};

let restore;
function openModal(label, cleanup) {
  restore = cleanup;
  viewer.setAttribute('aria-label', label);
  viewer.showModal();
  update();
}
viewer.addEventListener('close', () => {
  restore();
  content.replaceChildren();
  update();
});
$('.dismiss').onclick = () => viewer.close();
viewer.onclick = (e) => {
  if (e.target === viewer) viewer.close();
};

function addScene([id, label, dataset]) {
  const scene = document.createElement('article');
  scene.className = 'scene';
  scene.dataset.scene = id;
  scene.dataset.collection = dataset;
  const title = document.createElement('h3');
  title.textContent = label;
  scene.append($('#player').content.cloneNode(true));
  const stage = $('.stage', scene),
    meta = $('.meta', scene);
  meta.prepend(title);
  $('.scan', scene).textContent = dataset + ' / ' + id.padStart(3, '0');
  const canvas = $('canvas', scene),
    ctx = canvas.getContext('2d', { alpha: false });
  const wipe = $('.wipe', scene),
    material = $('.material', scene),
    select = $('select', material);
  const video = document.createElement('video'),
    poster = new Image();
  video.muted = video.playsInline = video.loop = true;
  video.preload = 'none';
  if (id === '114') wipe.value = '59';
  wipe.setAttribute('aria-label', label + ' original percentage');
  select.setAttribute('aria-label', label + ' replacement texture');
  for (const [key, name] of Object.entries(names)) select.add(new Option(name, key));

  let switching = false;
  // Each frame packs the original and the three textures in menu order.
  function draw() {
    if (switching) return;
    const source = video.readyState >= 2 ? video : poster;
    if (source === poster && (!poster.complete || !poster.naturalWidth)) return;
    const size = source === video ? video.videoHeight : poster.naturalHeight;
    if (canvas.width !== size) canvas.width = canvas.height = size;
    const x = Math.round((size * wipe.valueAsNumber) / 100);
    const offset = (select.selectedIndex + 1) * size;
    if (x) ctx.drawImage(source, 0, 0, x, size, 0, 0, x, size);
    if (x < size) ctx.drawImage(source, offset + x, 0, size - x, size, x, 0, size - x, size);
  }
  let callback;
  function cancelDraw() {
    if (callback === undefined) return;
    if (video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(callback);
    else cancelAnimationFrame(callback);
    callback = undefined;
  }
  function loop() {
    draw();
    if (video.paused) return;
    callback = video.requestVideoFrameCallback
      ? video.requestVideoFrameCallback(loop)
      : requestAnimationFrame(loop);
  }
  video.onplaying = () => {
    cancelDraw();
    loop();
  };
  video.onemptied = cancelDraw;
  video.onpause = () => {
    cancelDraw();
    draw();
  };
  video.onloadeddata = poster.onload = draw;
  video.onseeked = () => {
    switching = false;
    draw();
  };
  wipe.oninput = () => {
    stage.style.setProperty('--split', wipe.value + '%');
    wipe.setAttribute('aria-valuetext', wipe.value + '% original, ' + (100 - wipe.value) + '% edited');
    draw();
  };
  select.onchange = () => {
    const key = select.value;
    $('img', material).src = 'media/' + key + '.jpg';
    $('span', material).textContent = names[key];
    canvas.setAttribute(
      'aria-label',
      label + ' reconstruction and ' + names[key] + ' texture on the same camera path',
    );
    draw();
  };
  wipe.oninput();
  select.onchange();
  const preview = 'media/previews/' + id;
  const original = 'media/scenes/' + id;
  video.src = preview + '.mp4';
  function loadPoster() {
    if (!poster.src) poster.src = preview + '.webp';
  }

  // Keep the current frame visible while loading the larger video on demand.
  function setQuality(full) {
    const path = full ? original : preview;
    if (video.getAttribute('src') === path + '.mp4') return;
    const time = video.currentTime;
    switching = time > 0;
    video.onloadedmetadata = () => {
      if (time) video.currentTime = time;
    };
    video.preload = full || switching ? 'auto' : 'none';
    video.src = path + '.mp4';
    if (!time) poster.src = path + (full ? '.jpg' : '.webp');
  }
  $('#scenes').append(scene);
  register(scene, video, comparisons, loadPoster);
  const expand = $('.expand', scene);
  const atlasButton = $('.atlas-button', scene);
  const atlas = new Image();
  atlas.className = 'scene-atlas';
  atlas.alt = label + ' original RGB texture atlas';
  stage.after(atlas);
  expand.setAttribute('aria-label', 'Enlarge ' + label + ' comparison');

  function showAtlas(visible) {
    if (visible && !atlas.src) atlas.src = 'media/atlases/' + id + '.webp';
    scene.classList.toggle('show-atlas', visible);
    $('span', atlasButton).textContent = visible ? 'View render' : 'tex';
    atlasButton.title = visible ? 'View render' : 'View texture atlas';
    atlasButton.setAttribute('aria-label', atlasButton.title + ' for ' + label);
  }

  function enlarge(trigger) {
    const placeholder = document.createElement('div');
    placeholder.style.height = scene.offsetHeight + 'px';
    scene.replaceWith(placeholder);
    content.append(scene);
    meta.insertBefore(comparisons.button, atlasButton);
    atlasButton.removeAttribute('aria-haspopup');
    if (trigger === expand) setQuality(true);
    showAtlas(trigger === atlasButton);
    openModal(label + ' comparison and texture atlas', () => {
      placeholder.replaceWith(scene);
      $('.bar').append(comparisons.button);
      setQuality(false);
      showAtlas(false);
      atlasButton.setAttribute('aria-haspopup', 'dialog');
      trigger.focus({ preventScroll: true });
    });
  }
  expand.onclick = () => enlarge(expand);
  atlasButton.onclick = () => {
    if (!viewer.open) return enlarge(atlasButton);
    if (scene.classList.contains('show-atlas')) setQuality(true);
    showAtlas(!scene.classList.contains('show-atlas'));
    update();
  };
  showAtlas(false);
}

const more = $('#more');
const filters = $('.filters');
const tabs = [...filters.querySelectorAll('[data-filter]')];
const featured = 3;
scenes.slice(0, featured).forEach(addScene);
more.hidden = false;

function filterScenes(dataset) {
  for (const tab of tabs) tab.setAttribute('aria-pressed', String(tab.dataset.filter === dataset));
  for (const card of $('#scenes').children) {
    card.hidden = dataset !== '' && card.dataset.collection !== dataset;
  }
}
for (const tab of tabs) {
  const dataset = tab.dataset.filter;
  $('span', tab).textContent = scenes.filter(([, , name]) => !dataset || name === dataset).length;
  tab.onclick = () => filterScenes(dataset);
}

function setExpanded(expanded) {
  if (expanded && $('#scenes').childElementCount === featured) scenes.slice(featured).forEach(addScene);
  filters.hidden = !expanded;
  more.setAttribute('aria-expanded', String(expanded));
  $('span', more).textContent = expanded ? 'See less' : 'See more';
  filterScenes('');
  if (!expanded) {
    for (const card of [...$('#scenes').children].slice(featured)) card.hidden = true;
  }
  (expanded ? tabs[0] : more).focus({ preventScroll: true });
  $('#results').scrollIntoView({ block: 'start', behavior: 'instant' });
}
more.onclick = () => setExpanded(filters.hidden);
$('#collapse').onclick = () => setExpanded(false);

// Keep the displayed measurements as the single source for the five radar axes.
function drawRadar() {
  const svg = $('#uv-radar');
  const grid = $('.radar-grid', svg);
  const plots = $('.radar-plots', svg);
  const rows = [...document.querySelectorAll('.uv-values tbody tr')];
  const buttons = [...document.querySelectorAll('.uv-values button')];
  function add(parent, tag, attributes) {
    const el = document.createElementNS(svg.namespaceURI, tag);
    for (const [key, value] of Object.entries(attributes)) el.setAttribute(key, value);
    parent.append(el);
    return el;
  }
  function point(axis, score) {
    const angle = (2 * Math.PI * axis) / rows.length;
    return [270 + 148 * score * Math.sin(angle), 185 - 148 * score * Math.cos(angle)];
  }
  for (let ring = 5; ring > 0; ring--) {
    add(grid, 'polygon', { points: rows.map((_, i) => point(i, ring / 5)).join(' ') });
  }
  rows.forEach((_, i) => {
    const [x2, y2] = point(i, 1);
    add(grid, 'line', { x1: 270, y1: 185, x2, y2 });
  });

  buttons.forEach((button, col) => {
    const group = add(plots, 'g', { class: button.className });
    const points = rows.map((row, axis) => {
      const value = parseFloat(row.cells[col + 1].textContent) / Number(row.dataset.limit);
      return point(axis, row.hasAttribute('data-higher') ? value : 1 - value);
    });
    add(group, 'polygon', { points: points.join(' ') });
    points.forEach(([cx, cy], axis) => {
      const dot = add(group, 'circle', { cx, cy, r: 4.5 });
      const cells = rows[axis].cells;
      add(dot, 'title', {}).textContent =
        button.textContent + ' · ' + cells[0].textContent + ' ' + cells[col + 1].textContent;
    });
    button.onclick = () => {
      const hide = button.getAttribute('aria-pressed') === 'true';
      button.setAttribute('aria-pressed', String(!hide));
      group.style.display = hide ? 'none' : '';
      const active = buttons.filter(b => b.getAttribute('aria-pressed') === 'true');
      for (const b of buttons) b.disabled = active.length === 1 && b === active[0];
    };
  });
}
drawRadar();
