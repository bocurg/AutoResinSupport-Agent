// Raw facet IDs are permanent. Only the separate BVH permutation is reordered.
export const add = (a,b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]];
export const sub = (a,b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
export const mul = (a,s) => [a[0]*s, a[1]*s, a[2]*s];
export const dot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
export const cross = (a,b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
export const unit = a => mul(a, 1/(Math.sqrt(dot(a,a)) || 1));
const vec = (array,i) => [array[i],array[i+1],array[i+2]];
const normal = (m,i) => vec(m.normals,3*i);

function adjacency(v,areas) {
  const ids = new Map(), edges = new Map(), stride = v.length/3+1;
  const links = new Int32Array(v.length/3).fill(-1);
  const vertex = i => {
    const k = Math.round(v[i]*1e5)+','+Math.round(v[i+1]*1e5)+','+Math.round(v[i+2]*1e5);
    if (!ids.has(k)) ids.set(k,ids.size);
    return ids.get(k);
  };
  for (let f=0;f<areas.length;f++) {
    const a=vertex(f*9), b=vertex(f*9+3), c=vertex(f*9+6);
    if (!areas[f] || a===b || b===c || c===a) continue;
    const tri = [a,b,c];
    for (let e=0;e<3;e++) {
      const x=tri[e], y=tri[(e+1)%3];
      const key=Math.min(x,y)*stride+Math.max(x,y), slot=3*f+e;
      const prev=edges.get(key);
      if (prev===undefined) edges.set(key,slot);
      else if (prev>=0) {
        if (links[prev]===-1) {
          links[slot]=prev;
          links[prev]=slot;
        } else {
          // The third incidence cancels the original pair, including reverse traversal.
          links[links[prev]]=-1;
          links[prev]=-1;
          edges.set(key,-1);
        }
      }
    }
  }
  for (let i=0;i<links.length;i++) if (links[i]>=0) links[i]=Math.floor(links[i]/3);
  return links;
}

export function indexMesh(v) {
  const n=v.length/9, order=new Uint32Array(n), centers=new Float32Array(3*n);
  const normals=new Float32Array(3*n), areas=new Float64Array(n);
  let total=0;
  for (let f=0;f<n;f++) {
    const i=f*9, a=vec(v,i), b=vec(v,i+3), c=vec(v,i+6);
    const d=cross(sub(b,a),sub(c,a));
    areas[f]=Math.sqrt(dot(d,d))/2;
    total+=areas[f];
    normals.set(unit(d),3*f);
    centers.set(mul(add(add(a,b),c),1/3),3*f);
    order[f]=f;
  }
  const links=adjacency(v,areas);
  // Internal nodes have two child indices. Leaves store ~start and end.
  let used=0;
  const bounds=new Float32Array(12*n), nodes=new Int32Array(4*n);
  function split(start,end,depth) {
    const id=used++, base=id*6;
    for (let k=0;k<3;k++) {bounds[base+k]=Infinity;bounds[base+k+3]=-Infinity;}
    for (let i=start;i<end;i++) {
      const p=order[i]*9;
      for (let k=0;k<3;k++) {
        bounds[base+k]=Math.min(bounds[base+k],v[p+k],v[p+3+k],v[p+6+k]);
        bounds[base+3+k]=Math.max(bounds[base+3+k],v[p+k],v[p+3+k],v[p+6+k]);
      }
    }
    if (end-start<=12 || depth>=40) {
      nodes[id*2]=~start;
      nodes[id*2+1]=end;
      return id;
    }
    let axis=0;
    for (let k=1;k<3;k++)
      if (bounds[base+3+k]-bounds[base+k]>bounds[base+3+axis]-bounds[base+axis]) axis=k;
    const mid=(bounds[base+axis]+bounds[base+axis+3])/2;
    let cut=start;
    for (let i=start;i<end;i++) if (centers[3*order[i]+axis]<mid) {
      const tmp=order[i];order[i]=order[cut];order[cut++]=tmp;
    }
    if (cut===start || cut===end) cut=(start+end)>>>1;
    nodes[id*2]=split(start,cut,depth+1);
    nodes[id*2+1]=split(cut,end,depth+1);
    return id;
  }
  split(0,n,0);
  return {v,order,links,normals,areas,total,bounds:bounds.slice(0,6*used),nodes:nodes.slice(0,2*used)};
}

export function patch(m,seed,angle) {
  const seen=new Uint8Array(m.areas.length), queue=new Uint32Array(seen.length);
  const limit=Math.cos(angle*Math.PI/180);
  let tail=1;
  queue[0]=seed;seen[seed]=1;
  for (let head=0;head<tail;head++) {
    const f=queue[head], n=normal(m,f);
    for (let e=3*f;e<3*f+3;e++) {
      const g=m.links[e];
      if (g>=0 && !seen[g] && dot(n,normal(m,g))>=limit) {
        queue[tail++]=g;seen[g]=1;
      }
    }
  }
  return queue.subarray(0,tail);
}

function visit(m,test,leaf) {
  const todo=[0];
  while(todo.length) {
    const id=todo.pop();
    if (!test(6*id)) continue;
    const a=m.nodes[2*id], b=m.nodes[2*id+1];
    if (a>=0) todo.push(a,b);
    else for (let i=~a;i<b;i++) leaf(m.order[i]);
  }
}

export function pick(m,origin,dir,limit=Infinity) {
  const {v,bounds}=m;
  let face=-1, t=limit;
  visit(m, base=>{
    let lo=0, hi=t;
    for (let k=0;k<3;k++) {
      const x=bounds[base+k]-origin[k], y=bounds[base+3+k]-origin[k];
      if (Math.abs(dir[k])<1e-12) {
        if (x>0 || y<0) return false;
      } else {
        const a=x/dir[k], b=y/dir[k];
        lo=Math.max(lo,Math.min(a,b));hi=Math.min(hi,Math.max(a,b));
        if (hi<lo) return false;
      }
    }
    return true;
  }, f=>{
    const a=vec(v,9*f), e=sub(vec(v,9*f+3),a), g=sub(vec(v,9*f+6),a);
    const h=cross(dir,g), det=dot(e,h);
    if (Math.abs(det)<1e-14) return;
    const s=sub(origin,a), u=dot(s,h)/det;
    if (u<0 || u>1) return;
    const q=cross(s,e), w=dot(dir,q)/det;
    if (w<0 || w+u>1) return;
    const d=dot(g,q)/det;
    if (d>=0 && d<t) {t=d;face=f;}
  });
  return face<0 ? null : {face, point:add(origin,mul(dir,t))};
}

// Closest point on the triangle, including a large facet whose centroid is outside the brush.
function nearest(p,a,b,c) {
  const ab=sub(b,a), ac=sub(c,a), ap=sub(p,a), d1=dot(ab,ap), d2=dot(ac,ap);
  if (d1<=0 && d2<=0) return a;
  const bp=sub(p,b),d3=dot(ab,bp),d4=dot(ac,bp);
  if (d3>=0 && d4<=d3) return b;
  const vc=d1*d4-d3*d2;
  if (vc<=0 && d1>=0 && d3<=0) return add(a,mul(ab,d1/(d1-d3)));
  const cp=sub(p,c),d5=dot(ab,cp),d6=dot(ac,cp);
  if (d6>=0 && d5<=d6) return c;
  const vb=d5*d2-d1*d6;
  if (vb<=0 && d2>=0 && d6<=0) return add(a,mul(ac,d2/(d2-d6)));
  const va=d3*d6-d5*d4;
  if (va<=0 && d4>=d3 && d5>=d6) return add(b,mul(sub(c,b),(d4-d3)/(d4-d3+d5-d6)));
  const k=1/(va+vb+vc);
  return add(a,add(mul(ab,vb*k),mul(ac,vc*k)));
}

export function brush(m,hit,dir,radius,visible=true) {
  const {v,bounds}=m, p=hit.point, out=[];
  visit(m,base=>{
    let d=0;
    for (let k=0;k<3;k++) d+=Math.max(0,bounds[base+k]-p[k],p[k]-bounds[base+3+k])**2;
    return d<=radius*radius;
  },f=>{
    if (!m.areas[f] || (visible && dot(normal(m,f),dir)>=-1e-7)) return;
    const a=vec(v,9*f), b=vec(v,9*f+3), c=vec(v,9*f+6);
    const q=nearest(p,a,b,c), delta=sub(q,p);
    if (dot(delta,delta)>radius*radius) return;
    if (visible && f!==hit.face) {
      const sample=add(q,mul(sub(mul(add(add(a,b),c),1/3),q),1e-5));
      // A second BVH ray rejects occluded, forward-facing layers behind the first skin.
      if (pick(m,add(sample,mul(dir,-1e-6)),mul(dir,-1))) return;
    }
    out.push(f);
  });
  return out;
}

export function runs(bits,role) {
  const result=[];
  for (let i=0;i<bits.length;) {
    if (bits[i]!==role) {i++; continue;}
    const start=i;
    while (i<bits.length && bits[i]===role) i++;
    result.push([start,i-start]);
  }
  return result;
}
