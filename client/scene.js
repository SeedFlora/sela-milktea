import {
  DirectionalLight, DynamicDrawUsage, Group, HemisphereLight, InstancedMesh,
  MathUtils, Matrix4, NeutralToneMapping,
  OrthographicCamera, PMREMGenerator, Scene, WebGLRenderer,
} from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const turn = Math.PI * 2;
const rad = MathUtils.degToRad;
const limit = MathUtils.clamp;

// A tapered glass has a strong rim at grazing angles. The strip lights
// reflect in view space, so their highlights do not turn with the label.
function glass(material) {
  material.onBeforeCompile = shader => {
    shader.fragmentShader = shader.fragmentShader.replace('#include <opaque_fragment>', `
      float rim = pow(1.0-clamp(abs(normal.z),0.0,1.0),2.3);
      float bands = 1.0-smoothstep(.014,.070,abs(normal.x+.78));
      bands += .75*(1.0-smoothstep(.005,.036,abs(normal.x-.86)));
      outgoingLight = mix(outgoingLight,vec3(1.27,1.25,1.11),clamp(.66*rim+.75*bands,0.0,1.0));
      diffuseColor.a = min(.85,diffuseColor.a+.60*rim+.23*bands);
      #include <opaque_fragment>
    `);
  };
}

// Each pearl keeps its own height and angular velocity. We simulate the
// visible layer against the curved wall and batch the 43 spheres in two draws.
function tapioca(cup) {
  const groups = new Map(), pearls = [], matrix = new Matrix4();
  cup.traverse(node => {
    if (!node.isMesh || !node.name.startsWith('Pearl-')) return;
    if (!groups.has(node.material)) groups.set(node.material, []);
    groups.get(node.material).push(node);
  });
  const batches = [];
  for (const [material, nodes] of groups) {
    const batch = new InstancedMesh(nodes[0].geometry, material, nodes.length);
    batch.instanceMatrix.setUsage(DynamicDrawUsage);
    batch.frustumCulled = false;
    cup.add(batch);
    batches.push(batch);
    nodes.forEach((node, index) => {
      const { x, y, z } = node.position;
      const a = Math.atan2(x, z), r = node.scale.x;
      pearls.push({ batch, index, a, y, r, a0: a, y0: y, va: 0, vy: 0,
        inset: Math.max(r + .036, .718 + .106*y - Math.hypot(x, z)) });
      node.removeFromParent();
    });
  }
  let time = 0, current = 0, stir = 0, speed = 0;
  function contain(p) {
    const floor = .083 + p.r, ceiling = 1.025 - p.r;
    if (p.y < floor || p.y > ceiling) p.vy *= -.16;
    p.y = limit(p.y, floor, ceiling);
  }
  return (elapsed, change, reduced) => {
    if (!reduced) {
      speed = limit(speed - 3.2 * change, -4.1, 4.1);
      stir = Math.min(1, stir + .82 * Math.abs(change));
      const steps = Math.max(1, Math.ceil(elapsed * 75));
      const dt = elapsed / steps;
      for (let k = 0; k < steps; k++) {
        speed *= Math.exp(-2.85 * dt);
        current += speed * dt;
        stir *= Math.exp(-1.63 * dt);
        time += dt * (2.05 + 4.2 * stir);
        for (const p of pearls) {
          const phase = p.a0 * 2 + 5.3 * p.y0;
          const flow = Math.sin(time + phase);
          const drift = .13 * Math.sin(time * .74) + (.045 + .1 * stir) * flow;
          const a = p.a0 + current + drift + speed * (p.y0 - .42) * .19;
          const y = p.y0 + (.06 + .12 * stir) * Math.sin(time * 1.17 + phase)
                    + .028 * Math.cos(time * 1.64 + p.a0) + .115 * stir;
          p.va += (92 * (a - p.a) - 14 * p.va) * dt;
          p.vy += (112 * (y - p.y) - 12 * p.vy) * dt;
          p.a += p.va * dt;
          p.y += p.vy * dt;
          contain(p);
        }
        // Separate neighbors along the cylinder, wrapping around its seam.
        // Radius .56 is slightly inside all the bead centers.
        for (let pass = 0; pass < 3; pass++) {
          for (let i = 0; i < pearls.length; i++) {
            const p = pearls[i];
            for (let j = i + 1; j < pearls.length; j++) {
              const q = pearls[j], dy = q.y - p.y, diameter = p.r + q.r + .002;
              if (Math.abs(dy) >= diameter) continue;
              const d = q.a - p.a;
              const arc = d - turn * Math.round(d / turn);
              if (Math.abs(arc) > .41) continue;
              const dx = 1.12 * Math.sin(arc * .5);
              const distance = Math.sqrt(dx*dx + dy*dy);
              if (distance >= diameter) continue;
              const correction = .5 * (diameter - distance) / Math.max(.00001, distance);
              p.a -= arc * correction;
              q.a += arc * correction;
              p.y -= dy * correction;
              q.y += dy * correction;
              contain(p);
              contain(q);
            }
          }
        }
      }
    }
    for (const p of pearls) {
      const radius = .718 + .106*p.y - p.inset;
      matrix.makeScale(p.r, p.r, p.r);
      matrix.setPosition(Math.sin(p.a) * radius, p.y, Math.cos(p.a) * radius);
      p.batch.setMatrixAt(p.index, matrix);
    }
    for (const batch of batches) batch.instanceMatrix.needsUpdate = true;
    return reduced ? 0 : .022 * speed + .032 * stir * Math.sin(time * 1.8);
  };
}

function studio(scene, renderer) {
  // A small environment gives the PET and ice broad, soft reflections.
  const hdr = renderer.extensions.has('EXT_color_buffer_float');
  scene.add(new HemisphereLight(0xfff7e9, 0xffdfbc, hdr ? 0.65 : 1.85));
  function lamp(color, intensity, x, y, z) {
    const light = new DirectionalLight(color, intensity);
    light.position.set(x, y, z);
    scene.add(light);
  }
  lamp(0xfff5eb, 2.15, -3.8, 3.4, 4.5);
  lamp(0xd7effb, 0.92, 4, 1.25, 3);
  lamp(0xffe7c3, 2.65, 3, 3.1, -1.7);
  if (!hdr) return;
  const room = new RoomEnvironment();
  const generator = new PMREMGenerator(renderer);
  try {
    const target = generator.fromScene(room, 0.025, 0.1, 100, { size: 64 });
    scene.environment = target.texture;
    scene.environmentIntensity = 0.52;
    return target;
  } finally {
    generator.dispose();
    room.dispose();
  }
}

export async function mount(host) {
  const button = host.querySelector('.rotate');
  const stirButton = host.querySelector('.stir');
  const canvas = document.createElement('canvas');
  canvas.setAttribute('aria-hidden', 'true');
  canvas.style.touchAction = 'pan-y pinch-zoom';
  canvas.style.cursor = 'grab';
  const events = new AbortController();
  const listen = (el, name, fn) => el.addEventListener(name, fn, { signal: events.signal });
  const scene = new Scene();
  let renderer, reflection, observer, visibility, frame = 0, timer = 0;
  let closed = false, visible = true;

  // The poster stays in place until the first successful frame. It also
  // handles WebGL being unavailable, a failed fetch, or a lost context.
  function dispose() {
    if (closed) return;
    closed = true;
    cancelAnimationFrame(frame);
    clearTimeout(timer);
    events.abort();
    observer?.disconnect();
    visibility?.disconnect();
    host.classList.remove('ready');
    button.disabled = true;
    canvas.remove();
    scene.traverse(node => {
      if (!node.isMesh) return;
      if (node.isInstancedMesh) node.dispose();
      node.geometry.dispose();
      node.material.dispose();
    });
    reflection?.dispose();
    renderer?.dispose();
  }

  button.disabled = true;
  try {
    const options = { alpha: true, antialias: true, powerPreference: 'low-power' };
    const context = canvas.getContext('webgl2', options);
    if (!context) return dispose;
    renderer = new WebGLRenderer({ canvas, context, ...options });
    renderer.setClearColor(0, 0);
    renderer.toneMapping = NeutralToneMapping;
    renderer.toneMappingExposure = 1.06;

    const { scene: cup } = await new GLTFLoader().loadAsync('/assets/sela.glb');
    const camera = new OrthographicCamera(-1, 1, 1, -1, 0.1, 25);
    camera.position.z = 9;
    // The poster uses the same elevated view. Spin about the drink's own
    // vertical axis underneath the fixed clockwise tilt of the silhouette.
    const roll = new Group(), pitch = new Group(), spin = new Group();
    scene.add(roll);
    roll.add(pitch);
    pitch.add(spin);
    spin.add(cup);
    roll.rotation.z = -rad(10);
    pitch.rotation.x = rad(10.1);
    cup.position.y = -2.08;
    cup.rotation.y = -rad(8);
    if (context.isContextLost()) throw new Error('WebGL context lost');
    listen(canvas, 'webglcontextlost', dispose);
    // Draw the clear layers from inside out, independent of camera angle.
    const order = { '22': 1, '08': 2, '10': 3, '09': 4, '24': 5, '11': 6, '21': 7 };
    cup.traverse(node => {
      if (!node.isMesh || !node.material.transparent) return;
      node.material.depthWrite = false;
      if (node.material.name.startsWith('08')) glass(node.material);
      node.renderOrder = order[node.material.name.slice(0, 2)] ?? 1;
    });
    const animatePearls = tapioca(cup);
    reflection = studio(scene, renderer);
    const reduced = matchMedia('(prefers-reduced-motion: reduce)');
    let angle = 0, goal = 0, velocity = 0, previous = 0, stirring = 0;
    let width = 0, height = 0, density = 0, drag = null;
    host.prepend(canvas);

    function requestFrame() {
      clearTimeout(timer);
      if (!closed && visible && !document.hidden && !frame) frame = requestAnimationFrame(draw);
    }

    function draw(now) {
      frame = 0;
      if (closed || !visible || document.hidden || !width || !height) return;
      const dt = previous ? limit((now - previous) / 1000, 0, .067) : 0;
      const before = angle;
      if (reduced.matches || drag) {
        angle = goal;
        velocity = 0;
      } else {
        // Analytic critically damped spring, stable on slow mobile GPUs.
        const rate = 8.8, decay = Math.exp(-rate * dt);
        const delta = angle - goal, kick = velocity + rate * delta;
        angle = goal + (delta + kick * dt) * decay;
        velocity = (velocity - rate * kick * dt) * decay;
      }
      previous = now;
      const moving = Math.abs(goal - angle) > 0.0009 || Math.abs(velocity) > 0.006;
      const yawChange = angle - before;
      if (!moving && !drag) {
        angle = goal = goal % turn;
        velocity = 0;
      }
      spin.rotation.y = angle;
      // Keep the lettering facing the viewer while the liquid circulates.
      stirring = reduced.matches ? 0 : Math.max(0, stirring - dt);
      const t = 1.9 - stirring;
      const pulse = Math.sin(Math.PI * t / 1.9) ** 2;
      const tilt = animatePearls(dt, yawChange - 4.8 * pulse * dt, reduced.matches);
      roll.rotation.z = -rad(10) + tilt + .065 * pulse * Math.sin(t * 14);
      pitch.rotation.x = rad(10.1) + tilt * .58 + .045 * pulse * Math.cos(t * 14);
      try {
        renderer.render(scene, camera);
        if (context.isContextLost()) return dispose();
      } catch {
        return dispose();
      }
      if (!host.classList.contains('ready')) {
        button.disabled = false;
        host.classList.add('ready');
      }
      if (moving || drag || stirring > 0) requestFrame();
      else if (!reduced.matches) timer = setTimeout(requestFrame, 36);
    }

    function resize() {
      const w = host.clientWidth, h = host.clientHeight;
      const dpr = Math.min(window.devicePixelRatio || 1, 2, 1152 / Math.max(1, w, h));
      if (w === width && h === height && dpr === density) return;
      width = w;
      height = h;
      density = dpr;
      if (!w || !h) return;
      const half = Math.max(2.44, 1.42 * h / w);
      camera.top = half;
      camera.bottom = -half;
      camera.right = half * w / h;
      camera.left = -camera.right;
      camera.updateProjectionMatrix();
      renderer.setSize(Math.round(w * dpr), Math.round(h * dpr), false);
      requestFrame();
    }

    function rotateTo(next) {
      if (drag) return;
      goal = next;
      requestFrame();
    }
    function revolve() {
      const front = Math.round(angle / turn) * turn;
      if (reduced.matches) {
        // Discrete side and front views avoid a full-screen sweep.
        rotateTo(Math.abs(front - angle) < 0.01 ? front + Math.PI / 2 : front);
      } else {
        rotateTo(front + turn);
      }
    }
    listen(button, 'click', revolve);
    listen(stirButton, 'click', () => {
      stirring = 1.9;
      requestFrame();
    });
    listen(button, 'keydown', event => {
      if (event.altKey || event.metaKey || event.ctrlKey) return;
      const key = event.key;
      if (!['ArrowLeft', 'ArrowRight', 'Home'].includes(key)) return;
      event.preventDefault();
      const front = Math.round(angle / turn) * turn;
      if (key === 'Home') rotateTo(front);
      else rotateTo((Math.abs(goal - angle) > Math.PI ? angle : goal) +
                    rad(key === 'ArrowLeft' ? -20 : 20));
    });
    listen(canvas, 'pointerdown', event => {
      if (!event.isPrimary || event.button !== 0 || drag) return;
      canvas.setPointerCapture(event.pointerId);
      drag = { id: event.pointerId, x: event.clientX, y: event.clientY, start: angle, moved: false };
      canvas.style.cursor = 'grabbing';
      goal = angle;
      velocity = 0;
    });
    listen(canvas, 'pointermove', event => {
      if (drag?.id !== event.pointerId) return;
      if (Math.hypot(event.clientX - drag.x, event.clientY - drag.y) > 5) drag.moved = true;
      if (!drag.moved) return;
      goal = drag.start + (event.clientX - drag.x) * turn / Math.max(160, width);
      requestFrame();
    });
    function endDrag(event) {
      if (drag?.id !== event.pointerId) return;
      const tapped = event.type === 'pointerup' && !drag.moved;
      drag = null;
      canvas.style.cursor = 'grab';
      if (tapped) revolve();
      else requestFrame();
    }
    for (const kind of ['pointerup', 'pointercancel', 'lostpointercapture']) {
      listen(canvas, kind, endDrag);
    }
    listen(reduced, 'change', requestFrame);
    listen(document, 'visibilitychange', requestFrame);
    if ('IntersectionObserver' in window) {
      visibility = new IntersectionObserver(([entry]) => {
        visible = entry.isIntersecting;
        previous = 0;
        requestFrame();
      });
      visibility.observe(host);
    }
    observer = new ResizeObserver(resize);
    observer.observe(host);
    listen(window, 'resize', resize);
    resize();
  } catch {
    dispose();
  }
  return dispose;
}
