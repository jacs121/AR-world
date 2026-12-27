// Geometry and patch tracking. Camera axes: x right, y down, z forward.
// AlvaAR pose: R(i,j) = pose[4*i+j] (camera to world), camera centre = pose[12..14].
export const sub = (a,b) => a.map((v,i)=>v-b[i]);
const dot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const unit = a => { const n=Math.hypot(...a); return a.map(v=>v/n); };

export function rayFromPixel(pose, K, x, y) {
  const c = unit([(x-K.cx)/K.fx, (y-K.cy)/K.fy, 1]);
  return {
    o: [pose[12], pose[13], pose[14]],
    d: [0,1,2].map(i => pose[4*i]*c[0] + pose[4*i+1]*c[1] + pose[4*i+2]*c[2])
  };
}

export function toCamera(pose, P) {
  const q = sub(P, [pose[12], pose[13], pose[14]]);
  return [0,1,2].map(j => pose[j]*q[0] + pose[4+j]*q[1] + pose[8+j]*q[2]);
}

export function project(pose, K, P) {
  const c = toCamera(pose, P);
  if (c[2] <= 1e-6) return null;
  return {x: K.fx*c[0]/c[2]+K.cx, y: K.fy*c[1]/c[2]+K.cy, z: c[2]};
}

// Point closest to both rays. null if the views are too similar or disagree.
export function triangulate(a, b, minDeg = 3) {
  const cos = dot(a.d, b.d);
  if (cos > Math.cos(minDeg*Math.PI/180)) return null;
  const w = sub(a.o, b.o), d = dot(a.d, w), e = dot(b.d, w), den = 1-cos*cos;
  const s = (cos*e-d)/den, t = (e-cos*d)/den;
  if (s <= 0 || t <= 0) return null;
  const p = a.o.map((v,i)=>v+s*a.d[i]), q = b.o.map((v,i)=>v+t*b.d[i]);
  if (Math.hypot(...sub(p,q)) > .05*Math.min(s,t)) return null;
  return p.map((v,i)=>(v+q[i])/2);
}

// Newest sighting plus the most recent earlier one from a different enough angle.
export function locate(sightings) {
  const last = sightings[sightings.length-1];
  for (let i=sightings.length-2; i>=0; i--) {
    const P = triangulate(sightings[i], last);
    if (P) return P;
  }
  return null;
}

// ---- appearance tracking ----
const R = 15;                       // 31x31 patch
export function grab(img, x, y, scale = 1) {
  const {g, w, h} = img, out = new Float32Array((2*R+1)**2);
  let n = 0, mean = 0, norm = 0;
  for (let j=-R; j<=R; j++) for (let i=-R; i<=R; i++, n++) {
    const u = Math.round(x+i*scale), v = Math.round(y+j*scale);
    if (u<0 || v<0 || u>=w || v>=h) return null;
    mean += out[n] = g[v*w+u];
  }
  mean /= n;
  for (let k=0; k<n; k++) { out[k]-=mean; norm+=out[k]*out[k]; }
  if (norm < n*25) return null;     // too plain to recognise
  norm = Math.sqrt(norm);
  for (let k=0; k<n; k++) out[k]/=norm;
  return out;
}
export const similarity = (a,b) => { let s=0; for (let i=0;i<a.length;i++) s+=a[i]*b[i]; return s; };

// Best match for the patch near (x,y). scale = apparent size change.
export function search(img, tpl, x, y, radius, scale = 1) {
  let best = {score:-1, x, y};
  const tryAt = (u,v) => {
    const p = grab(img, u, v, scale);
    if (!p) return;
    const score = similarity(tpl, p);
    if (score > best.score) best = {score, x:u, y:v};
  };
  for (let v=-radius; v<=radius; v+=3) for (let u=-radius; u<=radius; u+=3)
    tryAt(Math.round(x)+u, Math.round(y)+v);
  const c = {...best};
  for (let v=-2; v<=2; v++) for (let u=-2; u<=2; u++) tryAt(c.x+u, c.y+v);
  return best;
}

export class ObjectFinder {
  constructor(K) { this.K = K; this.clear(); }
  clear() { this.first=this.recent=this.pos=this.P=null; this.sightings=[]; this.visible=false; this.depth=null; }

  select(img, x, y) {
    const t = grab(img, x, y);
    if (!t) return false;
    this.clear();
    this.first = this.recent = t;
    this.pos = {x, y}; this.selectPose = true;
    return true;
  }

  update(img, pose) {
    if (!this.first) return;
    const K = this.K;
    const predicted = this.P && project(pose, K, this.P);
    // Once located, only look where geometry says the object should be.
    if (this.P && !predicted) { this.visible=false; return; }
    const at = predicted || this.pos;
    const inFrame = at.x>R && at.y>R && at.x<img.w-R && at.y<img.h-R;
    let m = {score:-1};
    if (inFrame) {
      // Closer to the object means it looks bigger.
      const scale = predicted && this.depth ? this.depth/predicted.z : 1;
      const radius = this.visible ? 18 : 42;
      m = search(img, this.recent, at.x, at.y, radius, 1);
      if (m.score < .8) {
        const f = search(img, this.first, at.x, at.y, radius, scale);
        if (f.score > m.score) m = f;
      }
    }
    this.visible = m.score > (this.visible ? .72 : .8);
    if (!this.visible) return;
    this.pos = {x:m.x, y:m.y};
    const patch = grab(img, m.x, m.y);
    // Follow gradual viewpoint changes without drifting off the object.
    if (patch && m.score > .88 && similarity(patch, this.first) > .5) this.recent = patch;
    this.sightings.push(rayFromPixel(pose, K, m.x, m.y));
    if (this.sightings.length > 200) this.sightings.shift();
    const P = locate(this.sightings);
    if (P) {
      this.P = P;
      if (!this.depth) this.depth = toCamera(pose, P)[2];
    }
  }
}
