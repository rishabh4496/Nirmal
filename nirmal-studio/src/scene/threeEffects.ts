import * as THREE from 'three'
import type { SceneEffectId } from './scenePrefsStore.ts'
import {
  GLSL_NOISE,
  buildCubesEffect,
  buildParticleEffect,
  buildTunnelEffect,
  mulberry32,
  syncBlending,
  type ThreeEffectHandle,
} from './threeShaderEffects.ts'

export type { ThreeEffectHandle, ThreeSceneFrameInput } from './threeShaderEffects.ts'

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

export function createThreeSceneEffect(id: SceneEffectId): ThreeEffectHandle {
  if (id === 'ribbons') return buildRibbonsEffect()
  if (id === 'tunnel') return buildTunnelEffect()
  if (id === 'cubes') return buildCubesEffect()
  if (id === 'helix') return buildParticleEffect('helix')
  if (id === 'galaxy') return buildParticleEffect('galaxy')
  return buildCrystalsEffect()
}
