'use strict';
const $ = (selector, root = document) => root.querySelector(selector);
const viewer = $('#viewer');
const content = $('.content');
const motion = matchMedia('(prefers-reduced-motion: reduce)');
const players = [];
const names = { chessboard: 'Checkerboard', ice: 'Ice', wood: 'Wood', red_brick: 'Red brick' };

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
    if (active && p.state.running) {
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
  }
  update();
});
document.addEventListener('visibilitychange', update);
function register(node, video, state) {
  players.push({ node, video, state, visible: false });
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
$('#watch').onclick = () => {
  const video = document.createElement('video');
  video.src = 'media/comparisons.mp4';
  video.controls = video.playsInline = video.muted = true;
  video.setAttribute('aria-label', 'DTU reconstructions and texture comparisons with Texture-GS');
  content.append(video);
  openModal('Supplementary video', () => video.pause());
  video.play().catch(() => {});
};

for (const scene of document.querySelectorAll('.gallery .scene')) {
  const title = $('h3', scene);
  const label = title.textContent;
  scene.append($('#player').content.cloneNode(true));
  const stage = $('.stage', scene),
    meta = $('.meta', scene);
  meta.prepend(title);
  $('.scan', scene).textContent = 'DTU / ' + scene.dataset.scan;
  const canvas = $('canvas', scene),
    ctx = canvas.getContext('2d', { alpha: false });
  const wipe = $('.wipe', scene),
    material = $('.material', scene),
    select = $('select', material);
  const video = document.createElement('video'),
    poster = new Image();
  video.muted = video.playsInline = video.loop = true;
  video.preload = 'none';
  if (scene.dataset.split) wipe.value = scene.dataset.split;
  wipe.setAttribute('aria-label', label + ' original percentage');
  select.setAttribute('aria-label', label + ' replacement texture');
  for (const key of scene.dataset.textures.split(' ')) select.add(new Option(names[key], key));

  // Both views share one video frame, including during pauses and seeks.
  function draw() {
    const source = video.readyState >= 2 ? video : poster;
    if (source === poster && (!poster.complete || !poster.naturalWidth)) return;
    const size = canvas.width,
      x = Math.round((size * wipe.valueAsNumber) / 100);
    if (x) ctx.drawImage(source, 0, 0, x, size, 0, 0, x, size);
    if (x < size) ctx.drawImage(source, size + x, 0, size - x, size, x, 0, size - x, size);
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
  video.onloadeddata = video.onseeked = poster.onload = draw;
  wipe.oninput = () => {
    stage.style.setProperty('--split', wipe.value + '%');
    wipe.setAttribute('aria-valuetext', wipe.value + '% original, ' + (100 - wipe.value) + '% edited');
    draw();
  };
  select.onchange = () => {
    const previousTime = video.currentTime;
    video.onloadedmetadata = () => {
      if (previousTime) video.currentTime = previousTime;
    };
    const key = select.value,
      file = 'media/' + scene.dataset.scene + '-' + key;
    $('img', material).src = 'media/' + key + '.jpg';
    $('span', material).textContent = names[key];
    canvas.setAttribute(
      'aria-label',
      label + ' reconstruction and ' + names[key] + ' texture on the same camera path',
    );
    poster.src = file + '.jpg';
    video.src = file + '.mp4';
    if (previousTime) {
      video.preload = 'auto';
      video.load();
    }
    update();
  };
  wipe.oninput();
  select.onchange();
  register(scene, video, comparisons);
  const expand = $('.expand', scene);
  expand.setAttribute('aria-label', 'Enlarge ' + label + ' comparison');
  expand.onclick = () => {
    const placeholder = document.createElement('div');
    placeholder.style.height = scene.offsetHeight + 'px';
    scene.replaceWith(placeholder);
    content.append(scene);
    meta.insertBefore(comparisons.button, material);
    openModal(label + ' comparison', () => {
      placeholder.replaceWith(scene);
      $('.bar').append(comparisons.button);
      expand.focus({ preventScroll: true });
    });
  };
}
