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

// Least-squares point closest to many rays, so one noisy sighting matters little.
function closest(rays) {
  const A=[0,0,0,0,0,0,0,0,0], b=[0,0,0];
  for (const {o,d} of rays)
    for (let i=0;i<3;i++) for (let j=0;j<3;j++) {
      const m=(i===j?1:0)-d[i]*d[j];
      A[3*i+j]+=m; b[i]+=m*o[j];
    }
  const det = M => M[0]*(M[4]*M[8]-M[5]*M[7]) - M[1]*(M[3]*M[8]-M[5]*M[6])
                 + M[2]*(M[3]*M[7]-M[4]*M[6]);
  const D=det(A);
  if (Math.abs(D)<1e-9) return null;
  return [0,1,2].map(c=>det(A.map((v,k)=>k%3===c ? b[(k-c)/3] : v))/D);
}

export function locate(rays) {
  // Needs at least one pair of views 3 degrees apart.
  const last=rays[rays.length-1];
  if (!rays.some(r=>dot(r.d,last.d)<Math.cos(3*Math.PI/180)
                 || dot(r.d,rays[0].d)<Math.cos(3*Math.PI/180))) return null;
  let used=rays, P=closest(used);
  for (let pass=0; P && pass<2; pass++) {   // drop rays that miss the point
    used=rays.filter(r=>{
      const q=sub(P,r.o), along=dot(q,r.d);
      return along>0 && Math.hypot(...sub(q,r.d.map(v=>v*along))) < .04*along;
    });
    if (used.length<2) return null;
    P=closest(used);
  }
  return P;
}

// ---- appearance tracking ----
const R = 15;                       // 31x31 patch
export function grab(img, x, y, scale = 1, angle = 0, out = new Float32Array((2*R+1)**2)) {
  const {g, w, h} = img;
  const cs = Math.cos(angle)*scale, sn = Math.sin(angle)*scale;
  let n = 0, mean = 0, norm = 0;
  for (let j=-R; j<=R; j++) for (let i=-R; i<=R; i++, n++) {
    const u = Math.round(x+i*cs-j*sn), v = Math.round(y+i*sn+j*cs);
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

// Best match near (x,y) for a patch seen at this apparent size and tilt.
const scratch = new Float32Array((2*R+1)**2);
export function search(img, tpl, x, y, rx, scale = 1, angle = 0, ry = rx) {
  const score = (u,v) =>
    grab(img, u, v, scale, angle, scratch) ? similarity(tpl, scratch) : -1;
  const top = [];                       // five best coarse positions
  for (let v=-ry; v<=ry; v+=3) for (let u=-rx; u<=rx; u+=3) {
    const c = {x:Math.round(x)+u, y:Math.round(y)+v};
    c.score = score(c.x, c.y);
    if (top.length<5 || c.score>top[4].score) {
      top.push(c); top.sort((a,b)=>b.score-a.score); top.length=Math.min(top.length,5);
    }
  }
  let best = top[0];
  for (const c of top)
    for (let v=-2; v<=2; v++) for (let u=-2; u<=2; u++) {
      const s = score(c.x+u, c.y+v);
      if (s > best.score) best = {score:s, x:c.x+u, y:c.y+v};
    }
  return best;
}

// How much bigger and how tilted a stored patch should look from this pose.
function warp(t, pose, P) {
  const c = [0,1,2].map(j =>
    pose[j]*t.right[0] + pose[4+j]*t.right[1] + pose[8+j]*t.right[2]);
  const dist = o => Math.hypot(...sub(P, o));
  return {
    angle: Math.atan2(c[1], c[0]),
    scale: P ? dist(t.o)/dist([pose[12],pose[13],pose[14]]) : 1
  };
}
const template = (patch, pose) => ({patch,
  right: [pose[0],pose[4],pose[8]], o: [pose[12],pose[13],pose[14]]});

const HOLD = 8;   // missed frames tolerated before the object counts as lost

export class ObjectFinder {
  constructor(K) { this.K = K; this.clear(); }
  clear() {
    this.first=this.recent=this.pos=this.P=this.pending=null;
    this.sightings=[]; this.visible=false; this.missed=HOLD;
    this.offset={x:0,y:0}; this.frames=0;
  }

  // Tracking restarted: keep what the object looks like, drop old coordinates.
  forgetPosition() {
    const patch = this.first?.patch || this.pending;
    this.clear();
    if (patch) this.first = this.recent = {patch, lost:true};
  }

  select(img, x, y) {
    const t = grab(img, x, y);
    if (!t) return false;
    this.clear();
    this.pending = t; this.pos = {x, y};
    return true;
  }

  // Used while AlvaAR has no pose: follow the object in the picture only.
  follow(img) {
    const patch = this.pending || this.first?.patch;
    if (!patch) return;
    const near = this.pos && search(img, patch, this.pos.x, this.pos.y, 18);
    this.visible = !!near && near.score > .7;
    if (this.visible) this.pos = {x:near.x, y:near.y};
  }

  update(img, pose) {
    if (this.pending) {
      this.first = this.recent = template(this.pending, pose);
      this.pending = null;
    }
    if (!this.first) return;
    if (this.first.lost) {                  // look over the whole frame
      const strip = 48, y = (this.frames++ % Math.ceil(img.h/strip))*strip + strip/2;
      const f = search(img, this.first.patch, img.w/2, y, img.w>>1, 1, 0, strip/2);
      if (f.score < .8) return;
      this.first = this.recent = template(this.first.patch, pose);
      this.pos = {x:f.x, y:f.y}; this.missed = 0;
    }
    const predicted = this.P && project(pose, this.K, this.P);
    const at = this.P ? predicted : this.pos;
    let m = {score:-1};
    if (at && at.x>-20 && at.y>-20 && at.x<img.w+20 && at.y<img.h+20) {
      // While lost, widen the search a little more on each frame.
      const lost = this.missed >= HOLD;
      const radius = lost ? Math.min(96, 45+3*(this.missed-HOLD)) : 18;
      for (const t of this.recent === this.first ? [this.first] : [this.recent, this.first]) {
        const w = warp(t, pose, this.P);
        const f = search(img, t.patch, at.x, at.y, radius, w.scale, w.angle);
        if (f.score > m.score) m = f;
        if (m.score > .85) break;
      }
    }
    // Easier to keep the object than to pick it up again.
    const far = at && Math.hypot(m.x-at.x, m.y-at.y) > 45;
    const found = m.score > (this.missed < HOLD ? .68 : far ? .85 : .76);
    this.missed = found ? 0 : Math.min(this.missed+1, 1000);
    this.visible = this.missed < HOLD;
    if (!found) return;
    this.pos = {x:m.x, y:m.y};
    const patch = grab(img, m.x, m.y);
    // Follow gradual viewpoint changes without drifting off the object.
    if (patch && m.score > .88) {
      const w = warp(this.first, pose, this.P);
      const back = grab(img, m.x, m.y, w.scale, w.angle);
      if (back && similarity(back, this.first.patch) > .5)
        this.recent = template(patch, pose);
    }
    this.sightings.push(rayFromPixel(pose, this.K, m.x, m.y));
    if (this.sightings.length > 200) this.sightings.shift();
    const P = locate(this.sightings);
    // Blend new measurements in so the saved position does not jump.
    if (P) this.P = this.P ? this.P.map((v,i)=>v+.15*(P[i]-v)) : P;
    // Learn how far the projection sits from where the object really appears.
    const s = this.P && project(pose, this.K, this.P);
    if (s) for (const k of ['x','y'])
      this.offset[k] = Math.max(-60, Math.min(60,
        this.offset[k] + .1*(m[k]-s[k]-this.offset[k])));
  }
}
