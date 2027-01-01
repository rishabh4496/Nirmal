import * as THREE from 'three'
import type { SceneEffectId } from './scenePrefsStore.ts'

export interface ThreeSceneFrameInput {
  time: number
  pointerX: number
  pointerY: number
  accentHex: string
  hotHex: string
  bgHex: string
  isLight: boolean
  strength: number
  isQuiet: boolean
}

export interface ThreeEffectHandle {
  id: SceneEffectId
  group: THREE.Group
  update(frame: ThreeSceneFrameInput): void
  dispose(): void
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

const GLSL_NOISE = `
  float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
  }
  float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
      mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
      u.y
    );
  }
`

function syncBlending(mat: THREE.ShaderMaterial, isLight: boolean): void {
  const target = isLight ? THREE.NormalBlending : THREE.AdditiveBlending
  if (mat.blending !== target) {
    mat.blending = target
    mat.needsUpdate = true
  }
}

/** 1. Prism Crystals — 54 instanced hexagonal bipyramid gems with flat-facet Fresnel glints. */
function buildCrystalsEffect(): ThreeEffectHandle {
  const COUNT = 54
  const sides = 6
  const rMid = 0.62
  const yWaist = 0.72
  const yTip = 1.68
  const verts: number[] = []
  for (let i = 0; i < sides; i += 1) {
    const a0 = (i / sides) * Math.PI * 2
    const a1 = ((i + 1) / sides) * Math.PI * 2
    const x0 = Math.cos(a0) * rMid, z0 = Math.sin(a0) * rMid
    const x1 = Math.cos(a1) * rMid, z1 = Math.sin(a1) * rMid
    const rx0 = x0 * 0.88, rz0 = z0 * 0.88
    const rx1 = x1 * 0.88, rz1 = z1 * 0.88
    verts.push(0, yTip, 0, x0, yWaist, z0, x1, yWaist, z1)
    verts.push(x0, yWaist, z0, rx0, -yWaist, rz0, x1, yWaist, z1)
    verts.push(x1, yWaist, z1, rx0, -yWaist, rz0, rx1, -yWaist, rz1)
    verts.push(0, -yTip, 0, rx1, -yWaist, rz1, rx0, -yWaist, rz0)
  }
  const geo = new THREE.InstancedBufferGeometry()
  geo.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3))
  geo.instanceCount = COUNT

  const rng = mulberry32(4211)
  const orbit = new Float32Array(COUNT * 4)
  const spin = new Float32Array(COUNT * 3)
  for (let i = 0; i < COUNT; i += 1) {
    const hero = i < 14
    orbit[i * 4] = hero ? 5.2 + rng() * 6.8 : 8.5 + rng() * 11.8
    orbit[i * 4 + 1] = (i / COUNT) * Math.PI * 2 + (rng() - 0.5) * 0.6
    orbit[i * 4 + 2] = (rng() - 0.5) * 14.5
    orbit[i * 4 + 3] = hero ? 1.05 + rng() * 0.95 : 0.38 + rng() * 0.65
    spin[i * 3] = (rng() > 0.5 ? 1 : -1) * (0.42 + rng() * 0.85)
    spin[i * 3 + 1] = (rng() - 0.5) * 1.1
    spin[i * 3 + 2] = rng()
  }
  geo.setAttribute('aOrbit', new THREE.InstancedBufferAttribute(orbit, 4))
  geo.setAttribute('aSpin', new THREE.InstancedBufferAttribute(spin, 3))

  const mat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    uniforms: {
      uTime: { value: 0 },
      uAccent: { value: new THREE.Color('#22d3ee') },
      uHot: { value: new THREE.Color('#a78bfa') },
      uOpacity: { value: 0.9 },
      uAdditive: { value: 1 },
    },
    vertexShader: `
      attribute vec4 aOrbit;
      attribute vec3 aSpin;
      uniform float uTime;
      varying vec3 vViewPos;
      varying vec3 vLocalPos;
      varying float vSeed;
      varying float vDepth;
      mat3 rotY(float a) { float c = cos(a), s = sin(a); return mat3(c,0.0,s, 0.0,1.0,0.0, -s,0.0,c); }
      mat3 rotX(float a) { float c = cos(a), s = sin(a); return mat3(1.0,0.0,0.0, 0.0,c,-s, 0.0,s,c); }
      mat3 rotZ(float a) { float c = cos(a), s = sin(a); return mat3(c,-s,0.0, s,c,0.0, 0.0,0.0,1.0); }
      void main() {
        float seed = aSpin.z;
        float t = uTime * 0.36;
        float angle = aOrbit.y + t * (0.18 + seed * 0.22);
        float bob = sin(t * (1.2 + seed) + seed * 12.0) * 0.9;
        vec3 center = vec3(cos(angle) * aOrbit.x, aOrbit.z + bob, sin(angle) * aOrbit.x * 0.72 - 2.2);
        mat3 m = rotY(t * aSpin.x + seed * 6.283) * rotX(aSpin.y + sin(t * 0.7 + seed * 9.0) * 0.35) * rotZ(seed * 3.14159);
        vec3 world = m * (position * aOrbit.w) + center;
        vec4 view = modelViewMatrix * vec4(world, 1.0);
        gl_Position = projectionMatrix * view;
        vViewPos = view.xyz;
        vLocalPos = position;
        vSeed = seed;
        vDepth = smoothstep(55.0, 12.0, -view.z);
      }
    `,
    fragmentShader: `
      uniform vec3 uAccent;
      uniform vec3 uHot;
      uniform float uOpacity;
      uniform float uAdditive;
      varying vec3 vViewPos;
      varying vec3 vLocalPos;
      varying float vSeed;
      varying float vDepth;
      void main() {
        vec3 n = normalize(cross(dFdx(vViewPos), dFdy(vViewPos)));
        vec3 v = normalize(-vViewPos);
        if (dot(n, v) < 0.0) n = -n;
        vec3 key = normalize(vec3(-0.65, 0.75, 0.55));
        vec3 fill = normalize(vec3(0.85, -0.25, 0.45));
        float diffKey = max(dot(n, key), 0.0);
        float diffFill = max(dot(n, fill), 0.0);
        float rim = pow(1.0 - max(dot(n, v), 0.0), 2.1);
        float spec1 = pow(max(dot(reflect(-key, n), v), 0.0), 24.0);
        float spec2 = pow(max(dot(reflect(-fill, n), v), 0.0), 16.0);
        float hueMix = clamp(smoothstep(-1.8, 1.8, vLocalPos.y) * 0.65 + diffFill * 0.5 + vSeed * 0.35 - 0.15, 0.0, 1.0);
        vec3 body = mix(uAccent, uHot, hueMix);
        vec3 col;
        float alpha;
        if (uAdditive > 0.5) {
          col = body * (0.3 + diffKey * 0.62 + rim * 0.88) + mix(uHot, vec3(1.0), 0.72) * (spec1 * 1.15 + spec2 * 0.75);
          alpha = (0.18 + rim * 0.56 + spec1 * 0.72 + spec2 * 0.45 + diffKey * 0.18) * vDepth * uOpacity;
        } else {
          vec3 shade = body * (0.58 + diffKey * 0.52 + diffFill * 0.25);
          col = mix(shade, vec3(1.0), clamp(spec1 * 0.85 + spec2 * 0.45, 0.0, 0.92));
          alpha = (0.42 + rim * 0.34 + spec1 * 0.22) * (0.35 + 0.65 * vDepth) * uOpacity;
        }
        gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.95));
      }
    `,
  })

  const group = new THREE.Group()
  const mesh = new THREE.Mesh(geo, mat)
  mesh.frustumCulled = false
  group.add(mesh)

  return {
    id: 'crystals',
    group,
    update(f) {
      syncBlending(mat, f.isLight)
      mat.uniforms.uTime.value = f.time
      mat.uniforms.uAccent.value.set(f.accentHex)
      mat.uniforms.uHot.value.set(f.hotHex)
      mat.uniforms.uAdditive.value = f.isLight ? 0 : 1
      const amp = f.strength * (f.isQuiet ? 0.55 : 1)
      mat.uniforms.uOpacity.value = (f.isLight ? 0.78 : 0.95) * amp
      group.rotation.x = 0.14 + f.pointerY * 0.24
      group.rotation.y = 0.25 + f.pointerX * 0.4
    },
    dispose() {
      geo.dispose()
      mat.dispose()
    },
  }
}

/** 2. Spectral Aurora — 4 sweeping 3D silk ribbons folding in depth. */
function buildRibbonsEffect(): ThreeEffectHandle {
  const CURTAINS = 4
  const segX = 96, segY = 16
  const positions: number[] = [], uvs: number[] = [], curtainIds: number[] = [], indices: number[] = []
  let vOffset = 0
  for (let c = 0; c < CURTAINS; c += 1) {
    const width = 46 + c * 4, height = 11 + (c % 2) * 3, baseY = -1.1 + (c - 1.5) * 1.85, baseZ = -2.5 - c * 4.2
    const tilt = (c - 1.5) * 0.09
    for (let iy = 0; iy <= segY; iy += 1) {
      const v = iy / segY
      for (let ix = 0; ix <= segX; ix += 1) {
        const u = ix / segX
        const x = (u - 0.5) * width
        const y = baseY + (v - 0.35) * height + x * tilt
        const z = baseZ + Math.sin(u * Math.PI * 2 + c * 1.1) * 2.8
        positions.push(x, y, z)
        uvs.push(u, v)
        curtainIds.push(c)
      }
    }
    const stride = segX + 1
    for (let iy = 0; iy < segY; iy += 1) {
      for (let ix = 0; ix < segX; ix += 1) {
        const a = vOffset + iy * stride + ix, b = a + 1, d = a + stride, e = d + 1
        indices.push(a, b, d, b, e, d)
      }
    }
    vOffset += (segX + 1) * (segY + 1)
  }
  const geo = new THREE.BufferGeometry()
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2))
  geo.setAttribute('aCurtain', new THREE.Float32BufferAttribute(curtainIds, 1))
  geo.setIndex(indices)

  const mat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    uniforms: {
      uTime: { value: 0 },
      uPointerX: { value: 0 },
      uPointerY: { value: 0 },
      uAccent: { value: new THREE.Color('#22d3ee') },
      uHot: { value: new THREE.Color('#a78bfa') },
      uOpacity: { value: 0.48 },
      uAdditive: { value: 1 },
    },
    vertexShader: `
      attribute float aCurtain;
      uniform float uTime;
      uniform float uPointerX;
      uniform float uPointerY;
      varying vec2 vUv;
      varying float vCurtain;
      varying float vWave;
      void main() {
        vUv = uv;
        vCurtain = aCurtain;
        float t = uTime * 0.48 + aCurtain * 1.9;
        vec3 p = position;
        float wave1 = sin(uv.x * 5.2 + t * 0.65 + aCurtain * 1.3) * 3.8;
        float wave2 = cos(uv.x * 11.0 - t * 0.9 + aCurtain * 2.1) * 1.45;
        p.z += wave1 + wave2 + uPointerX * (aCurtain - 1.5) * 1.5;
        p.y += sin(uv.x * 3.4 - t * 0.4 + aCurtain) * 1.8 + uv.y * 1.4 * sin(uv.x * 6.0 + t * 0.5) + uPointerY * 0.9;
        p.x += sin(uv.y * 2.6 + t * 0.5 + aCurtain) * 0.6;
        vWave = (wave2 + 1.45) / 2.9;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
      }
    `,
    fragmentShader: `
      ${GLSL_NOISE}
      uniform vec3 uAccent;
      uniform vec3 uHot;
      uniform float uTime;
      uniform float uOpacity;
      uniform float uAdditive;
      varying vec2 vUv;
      varying float vCurtain;
      varying float vWave;
      void main() {
        float t = uTime * 0.4 + vCurtain * 3.1;
        float rays = vnoise(vec2(vUv.x * 26.0 + sin(t * 0.35) * 1.6, vCurtain * 4.0 + t * 0.12));
        float fine = vnoise(vec2(vUv.x * 60.0 - t * 0.18, vCurtain * 7.0));
        float streak = pow(mix(rays, fine, 0.38), 1.32);
        float mask = smoothstep(0.0, 0.18, vUv.y) * smoothstep(1.0, 0.22, vUv.y)
          * smoothstep(0.0, 0.1, vUv.x) * smoothstep(1.0, 0.9, vUv.x);
        float shimmer = 0.62 + 0.38 * sin(vUv.x * 18.0 - t * 1.6 + vCurtain * 2.0);
        vec3 col = mix(uAccent, uHot, clamp(vUv.y * 0.82 + vWave * 0.36 + vCurtain * 0.12, 0.0, 1.0));
        if (uAdditive > 0.5) col *= 0.88 + streak * 0.72;
        float alpha = mask * (0.34 + streak * 0.86) * shimmer * uOpacity;
        gl_FragColor = vec4(col, alpha);
      }
    `,
  })

  const group = new THREE.Group()
  const mesh = new THREE.Mesh(geo, mat)
  mesh.frustumCulled = false
  group.add(mesh)

  return {
    id: 'ribbons',
    group,
    update(f) {
      syncBlending(mat, f.isLight)
      mat.uniforms.uTime.value = f.time
      mat.uniforms.uPointerX.value = f.pointerX
      mat.uniforms.uPointerY.value = f.pointerY
      mat.uniforms.uAccent.value.set(f.accentHex)
      mat.uniforms.uHot.value.set(f.hotHex)
      mat.uniforms.uAdditive.value = f.isLight ? 0 : 1
      mat.uniforms.uOpacity.value = (f.isLight ? 0.38 : 0.52) * f.strength * (f.isQuiet ? 0.55 : 1)
      group.rotation.set(0.08 - f.pointerY * 0.14, f.pointerX * 0.18, -0.06)
    },
    dispose() {
      geo.dispose()
      mat.dispose()
    },
  }
}

/** 3. Optical Tunnel — 26 beveled 3D hexagonal prism rings + 12 radial speed rails. */
function buildTunnelEffect(): ThreeEffectHandle {
  const RING_COUNT = 26, RAIL_COUNT = 12, sides = 8, rInner = 10.9, rOuter = 11.22
  const verts: number[] = [], ringIdx: number[] = [], uvs: number[] = []
  for (let i = 0; i < RING_COUNT; i += 1) {
    for (let s = 0; s < sides; s += 1) {
      const a0 = (s / sides) * Math.PI * 2, a1 = ((s + 1) / sides) * Math.PI * 2
      const c0 = Math.cos(a0), s0 = Math.sin(a0), c1 = Math.cos(a1), s1 = Math.sin(a1)
      const pts = [
        [c0 * rInner, s0 * rInner, 0], [c0 * rOuter, s0 * rOuter, 0], [c1 * rOuter, s1 * rOuter, 0],
        [c0 * rInner, s0 * rInner, 0], [c1 * rOuter, s1 * rOuter, 0], [c1 * rInner, s1 * rInner, 0],
      ]
      const u = [0, 1, 1, 0, 1, 0]
      for (let k = 0; k < 6; k += 1) {
        verts.push(pts[k]![0]!, pts[k]![1]!, pts[k]![2]!)
        ringIdx.push(i)
        uvs.push(u[k]!, s / sides)
      }
    }
  }
  const ringGeo = new THREE.BufferGeometry()
  ringGeo.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3))
  ringGeo.setAttribute('aRingIndex', new THREE.Float32BufferAttribute(ringIdx, 1))
  ringGeo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2))

  const segs = 36, rVerts: number[] = [], rT: number[] = [], rId: number[] = []
  for (let rail = 0; rail < RAIL_COUNT; rail += 1) {
    for (let s = 0; s < segs; s += 1) {
      rVerts.push(0, 0, 0, 0, 0, 0)
      rT.push(s / segs, (s + 1) / segs)
      rId.push(rail, rail)
    }
  }
  const railGeo = new THREE.BufferGeometry()
  railGeo.setAttribute('position', new THREE.Float32BufferAttribute(rVerts, 3))
  railGeo.setAttribute('aT', new THREE.Float32BufferAttribute(rT, 1))
  railGeo.setAttribute('aRail', new THREE.Float32BufferAttribute(rId, 1))

  const ringMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    uniforms: {
      uTime: { value: 0 }, uSteerX: { value: 0 }, uSteerY: { value: 0 },
      uAccent: { value: new THREE.Color('#22d3ee') }, uHot: { value: new THREE.Color('#a78bfa') },
      uOpacity: { value: 0.72 }, uAdditive: { value: 1 },
    },
    vertexShader: `
      attribute float aRingIndex;
      uniform float uTime, uSteerX, uSteerY;
      varying float vDepth, vPulse, vRing, vEdge;
      void main() {
        float rawZ = fract(aRingIndex / 26.0 + uTime * 0.22);
        float z = mix(-68.0, 22.0, rawZ);
        float bend = pow(1.0 - rawZ, 1.85);
        float twist = rawZ * 0.8 + sin(uTime * 0.4 + aRingIndex * 0.35) * 0.08;
        float cs = cos(twist), sn = sin(twist);
        vec3 pos = position;
        pos.xy = mat2(cs, -sn, sn, cs) * pos.xy * (1.0 + sin(uTime * 1.4 - rawZ * 6.283) * 0.04);
        pos.x += uSteerX * bend * 9.2;
        pos.y += uSteerY * bend * 6.2;
        pos.z += z;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
        vDepth = smoothstep(0.0, 0.22, rawZ) * smoothstep(1.0, 0.86, rawZ);
        float wavePos = fract(uTime * 0.36);
        vPulse = exp(-pow((rawZ - wavePos) * 7.0, 2.0)) * 0.75;
        vRing = rawZ;
        vEdge = uv.x;
      }
    `,
    fragmentShader: `
      uniform vec3 uAccent, uHot;
      uniform float uOpacity, uAdditive;
      varying float vDepth, vPulse, vRing, vEdge;
      void main() {
        float tubeCore = exp(-pow((vEdge - 0.5) * 3.1, 2.0));
        vec3 col = mix(uAccent, uHot, clamp(vPulse * 0.92 + pow(vRing, 1.8) * 0.42, 0.0, 1.0));
        if (uAdditive > 0.5) col += vec3(0.42) * tubeCore * (0.35 + vPulse);
        float alpha = vDepth * (0.35 + tubeCore * 0.72) * (0.55 + vPulse * 0.75) * uOpacity;
        gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.92));
      }
    `,
  })

  const railMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    uniforms: {
      uTime: { value: 0 }, uSteerX: { value: 0 }, uSteerY: { value: 0 },
      uAccent: { value: new THREE.Color('#22d3ee') }, uHot: { value: new THREE.Color('#a78bfa') },
      uOpacity: { value: 0.55 },
    },
    vertexShader: `
      attribute float aT, aRail;
      uniform float uTime, uSteerX, uSteerY;
      varying float vDepth, vStreak;
      void main() {
        float z = mix(-68.0, 22.0, aT);
        float bend = pow(1.0 - aT, 1.85);
        float ang = (aRail / 12.0) * 6.283185 + aT * 0.8;
        vec3 pos = vec3(cos(ang) * 11.2 + uSteerX * bend * 9.2, sin(ang) * 11.2 + uSteerY * bend * 6.2, z);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
        float dash = fract(aT * 3.0 - uTime * 0.72 + aRail * 0.17);
        vStreak = smoothstep(0.0, 0.18, dash) * smoothstep(0.65, 0.18, dash);
        vDepth = smoothstep(0.0, 0.25, aT) * smoothstep(1.0, 0.88, aT);
      }
    `,
    fragmentShader: `
      uniform vec3 uAccent, uHot;
      uniform float uOpacity;
      varying float vDepth, vStreak;
      void main() {
        vec3 col = mix(uAccent, uHot, vStreak * 0.8);
        gl_FragColor = vec4(col, vDepth * (0.14 + vStreak * 0.65) * uOpacity);
      }
    `,
  })

  const group = new THREE.Group()
  const rails = new THREE.LineSegments(railGeo, railMat)
  const rings = new THREE.Mesh(ringGeo, ringMat)
  rails.frustumCulled = false
  rings.frustumCulled = false
  group.add(rails, rings)

  return {
    id: 'tunnel',
    group,
    update(f) {
      syncBlending(ringMat, f.isLight)
      syncBlending(railMat, f.isLight)
      const sx = f.pointerX + Math.sin(f.time * 0.45) * 0.24
      const sy = -f.pointerY + Math.cos(f.time * 0.35) * 0.18
      const amp = f.strength * (f.isQuiet ? 0.55 : 1)
      ringMat.uniforms.uTime.value = f.time
      ringMat.uniforms.uSteerX.value = sx
      ringMat.uniforms.uSteerY.value = sy
      ringMat.uniforms.uAccent.value.set(f.accentHex)
      ringMat.uniforms.uHot.value.set(f.hotHex)
      ringMat.uniforms.uAdditive.value = f.isLight ? 0 : 1
      ringMat.uniforms.uOpacity.value = (f.isLight ? 0.65 : 0.72) * amp
      railMat.uniforms.uTime.value = f.time
      railMat.uniforms.uSteerX.value = sx
      railMat.uniforms.uSteerY.value = sy
      railMat.uniforms.uAccent.value.set(f.accentHex)
      railMat.uniforms.uHot.value.set(f.hotHex)
      railMat.uniforms.uOpacity.value = (f.isLight ? 0.52 : 0.58) * amp
    },
    dispose() {
      ringGeo.dispose(); railGeo.dispose(); ringMat.dispose(); railMat.dispose()
    },
  }
}

/** 4. Mosaic Plaza — 19x15 instanced 3D isometric breathing cube grid with glowing trims. */
function buildCubesEffect(): ThreeEffectHandle {
  const GX = 19, GZ = 15, COUNT = GX * GZ, SPACING = 1.62
  const rand = mulberry32(3191)
  const baseBox = new THREE.BoxGeometry(1, 1, 1)
  baseBox.translate(0, 0.5, 0)
  const geo = new THREE.InstancedBufferGeometry()
  geo.index = baseBox.index
  geo.attributes.position = baseBox.attributes.position
  geo.attributes.normal = baseBox.attributes.normal
  geo.attributes.uv = baseBox.attributes.uv
  geo.instanceCount = COUNT

  const aGrid = new Float32Array(COUNT * 4)
  const aSeed = new Float32Array(COUNT)
  const halfX = (GX - 1) * 0.5, halfZ = (GZ - 1) * 0.5
  const maxR = Math.hypot(halfX * SPACING, halfZ * SPACING)
  let k = 0
  for (let z = 0; z < GZ; z += 1) {
    for (let x = 0; x < GX; x += 1) {
      const gx = (x - halfX) * SPACING, gz = (z - halfZ) * SPACING
      const dist01 = Math.hypot(gx, gz) / maxR
      aGrid[k * 4] = gx
      aGrid[k * 4 + 1] = gz
      aGrid[k * 4 + 2] = dist01
      aGrid[k * 4 + 3] = 0.65 + (1 - dist01) * 2.3 * (0.45 + rand() * 0.75) + rand() * 0.85
      aSeed[k] = rand()
      k += 1
    }
  }
  geo.setAttribute('aGrid', new THREE.InstancedBufferAttribute(aGrid, 4))
  geo.setAttribute('aSeed', new THREE.InstancedBufferAttribute(aSeed, 1))

  const mat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    uniforms: {
      uTime: { value: 0 },
      uPointer: { value: new THREE.Vector2() },
      uOpacity: { value: 0.7 },
      uAdditive: { value: 1 },
      uAccent: { value: new THREE.Color('#22d3ee') },
      uHot: { value: new THREE.Color('#a78bfa') },
    },
    vertexShader: `
      attribute vec4 aGrid;
      attribute float aSeed;
      uniform float uTime;
      uniform vec2 uPointer;
      varying vec2 vUv;
      varying vec3 vNormalLocal;
      varying float vHeightNorm, vWave, vEdgeFade;
      void main() {
        vUv = uv;
        vNormalLocal = normal;
        vec2 xz = aGrid.xy;
        float dist = length(xz);
        float dFocus = length(xz - vec2(uPointer.x * 9.0, uPointer.y * 7.5));
        float pointerLift = exp(-dFocus * dFocus * 0.042) * 1.65;
        float w1 = sin(dist * 0.42 - uTime * 1.32) * 0.5 + 0.5;
        float w2 = sin((xz.x * 0.25 + xz.y * 0.19) + uTime * 0.92 + aSeed * 6.2831) * 0.5 + 0.5;
        float breath = w1 * 0.65 + w2 * 0.35;
        float targetH = max(0.35, aGrid.w + breath * (2.5 + aSeed * 1.4) + pointerLift);
        vec3 local = vec3(position.x * 1.18, position.y * targetH, position.z * 1.18);
        vec3 worldPos = vec3(xz.x + local.x, local.y - 3.6, xz.y + local.z);
        vHeightNorm = clamp(targetH / 8.5, 0.0, 1.0);
        vWave = clamp(breath * 0.8 + pointerLift * 0.35, 0.0, 1.0);
        vEdgeFade = 1.0 - smoothstep(0.66, 1.04, aGrid.z);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(worldPos, 1.0);
      }
    `,
    fragmentShader: `
      uniform float uOpacity, uAdditive;
      uniform vec3 uAccent, uHot;
      varying vec2 vUv;
      varying vec3 vNormalLocal;
      varying float vHeightNorm, vWave, vEdgeFade;
      void main() {
        float isTop = step(0.5, vNormalLocal.y);
        if (step(vNormalLocal.y, -0.5) > 0.5) discard;
        vec2 edge = min(vUv, 1.0 - vUv);
        float edgeLine = smoothstep(0.085, 0.025, min(edge.x, edge.y));
        float topInset = isTop * smoothstep(0.03, 0.0, abs(max(abs(vUv.x - 0.5), abs(vUv.y - 0.5)) - 0.32));
        float shade = isTop > 0.5 ? 1.0 : (vNormalLocal.z > 0.5 ? 0.68 : (vNormalLocal.x > 0.5 ? 0.54 : 0.42));
        float hotMix = clamp(isTop * (0.28 + vWave * 0.45) + edgeLine * 0.22 * vHeightNorm, 0.0, 1.0);
        vec3 col;
        float alpha;
        if (uAdditive > 0.5) {
          vec3 body = mix(uAccent * 0.65, uHot * 0.98, hotMix) * shade;
          col = body + uHot * (edgeLine * 0.34 + topInset * 0.28) + uAccent * edgeLine * 0.25;
          alpha = clamp(((isTop > 0.5 ? 0.17 : 0.055) + edgeLine * 0.42 + topInset * 0.22) * vEdgeFade * uOpacity, 0.0, 0.74);
        } else {
          vec3 base = mix(uAccent * 0.52, uAccent * 0.92, shade);
          vec3 roof = mix(uAccent * 0.85, uHot * 0.98, clamp(vWave * 0.6, 0.0, 1.0));
          col = mix(isTop > 0.5 ? roof : base, uAccent * 0.34, clamp(edgeLine * 0.5 + topInset * 0.35, 0.0, 1.0));
          alpha = clamp(0.72 * vEdgeFade * uOpacity, 0.0, 0.88);
        }
        if (alpha < 0.01) discard;
        gl_FragColor = vec4(col, alpha);
      }
    `,
  })

  const group = new THREE.Group()
  group.position.set(0, -0.8, -5.5)
  const mesh = new THREE.Mesh(geo, mat)
  mesh.frustumCulled = false
  group.add(mesh)

  return {
    id: 'cubes',
    group,
    update(f) {
      syncBlending(mat, f.isLight)
      mat.uniforms.uTime.value = f.time
      mat.uniforms.uPointer.value.set(f.pointerX, f.pointerY)
      mat.uniforms.uAccent.value.set(f.accentHex)
      mat.uniforms.uHot.value.set(f.hotHex)
      mat.uniforms.uAdditive.value = f.isLight ? 0 : 1
      mat.uniforms.uOpacity.value = (f.isLight ? 0.55 : 0.68) * f.strength * (f.isQuiet ? 0.55 : 1)
      group.rotation.set(0.56 + f.pointerY * 0.1, -0.52 + f.pointerX * 0.16, 0)
    },
    dispose() {
      baseBox.dispose()
      geo.dispose()
      mat.dispose()
    },
  }
}

/** 5 & 6. Temporal Helix / Aperture Nebula — glowing 3D soft- bokeh particle shaders. */
function buildParticleEffect(id: 'helix' | 'galaxy'): ThreeEffectHandle {
  const COUNT = id === 'galaxy' ? 1400 : 960
  const rng = mulberry32(id === 'galaxy' ? 7717 : 5319)
  const pos = new Float32Array(COUNT * 3)
  const meta = new Float32Array(COUNT * 3)
  for (let i = 0; i < COUNT; i += 1) {
    if (id === 'helix') {
      const strand = i % 2
      const t = (i / COUNT) * Math.PI * 8
      const r = 5.4 + (rng() - 0.5) * 1.1
      const y = ((i / COUNT) - 0.5) * 24
      const a = t + strand * Math.PI
      pos[i * 3] = Math.cos(a) * r
      pos[i * 3 + 1] = y
      pos[i * 3 + 2] = Math.sin(a) * r
      meta[i * 3] = strand
      meta[i * 3 + 1] = 0.7 + rng() * 1.5
      meta[i * 3 + 2] = rng()
    } else {
      const arm = i % 3
      const r = 1.4 + Math.pow(rng(), 0.72) * 18.5
      const a = (arm / 3) * Math.PI * 2 + r * 0.34 + (rng() - 0.5) * 0.65
      pos[i * 3] = Math.cos(a) * r
      pos[i * 3 + 1] = (rng() - 0.5) * (2.6 - Math.min(2.0, r * 0.08))
      pos[i * 3 + 2] = Math.sin(a) * r
      meta[i * 3] = r / 20
      meta[i * 3 + 1] = 0.8 + rng() * 1.9
      meta[i * 3 + 2] = rng()
    }
  }
  const geo = new THREE.BufferGeometry()
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3))
  geo.setAttribute('aMeta', new THREE.Float32BufferAttribute(meta, 3))

  const mat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    uniforms: {
      uTime: { value: 0 },
      uAccent: { value: new THREE.Color('#22d3ee') },
      uHot: { value: new THREE.Color('#a78bfa') },
      uOpacity: { value: 0.85 },
    },
    vertexShader: `
      attribute vec3 aMeta;
      uniform float uTime;
      varying float vMix, vAlpha;
      void main() {
        vec3 p = position;
        float spin = uTime * ${id === 'galaxy' ? '0.14' : '0.32'};
        float cs = cos(spin), sn = sin(spin);
        p.xz = mat2(cs, -sn, sn, cs) * p.xz;
        p.y += sin(uTime * 0.9 + aMeta.z * 6.283) * 0.35;
        vec4 mv = modelViewMatrix * vec4(p, 1.0);
        gl_Position = projectionMatrix * mv;
        gl_PointSize = clamp(aMeta.y * (150.0 / max(8.0, -mv.z)), 2.0, 26.0);
        vMix = clamp(aMeta.x * 0.7 + aMeta.z * 0.3, 0.0, 1.0);
        vAlpha = smoothstep(58.0, 12.0, -mv.z);
      }
    `,
    fragmentShader: `
      uniform vec3 uAccent, uHot;
      uniform float uOpacity;
      varying float vMix, vAlpha;
      void main() {
        float d = length(gl_PointCoord - vec2(0.5));
        if (d > 0.5) discard;
        float glow = pow(1.0 - d * 2.0, 1.85);
        vec3 col = mix(uAccent, uHot, vMix) + vec3(0.32) * pow(glow, 3.0);
        gl_FragColor = vec4(col, glow * vAlpha * uOpacity);
      }
    `,
  })

  const group = new THREE.Group()
  if (id === 'galaxy') group.rotation.x = 0.62
  else group.rotation.z = 0.28
  const points = new THREE.Points(geo, mat)
  points.frustumCulled = false
  group.add(points)

  return {
    id,
    group,
    update(f) {
      syncBlending(mat, f.isLight)
      mat.uniforms.uTime.value = f.time
      mat.uniforms.uAccent.value.set(f.accentHex)
      mat.uniforms.uHot.value.set(f.hotHex)
      mat.uniforms.uOpacity.value = (f.isLight ? 0.62 : 0.88) * f.strength * (f.isQuiet ? 0.55 : 1)
      const baseX = id === 'galaxy' ? 0.62 : 0.12
      group.rotation.x = baseX + f.pointerY * 0.22
      group.rotation.y = f.pointerX * 0.35
    },
    dispose() {
      geo.dispose()
      mat.dispose()
    },
  }
}

export function createThreeSceneEffect(id: SceneEffectId): ThreeEffectHandle {
  if (id === 'ribbons') return buildRibbonsEffect()
  if (id === 'tunnel') return buildTunnelEffect()
  if (id === 'cubes') return buildCubesEffect()
  if (id === 'helix') return buildParticleEffect('helix')
  if (id === 'galaxy') return buildParticleEffect('galaxy')
  return buildCrystalsEffect()
}
