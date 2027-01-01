import {add,sub,mul,cross,unit,pick} from './geometry.js';

const vs = `#version 300 es
precision highp float;
layout(location=0) in vec3 position;
uniform vec3 center, right, up, eye;
uniform vec3 scale;
uniform vec2 pan;
uniform highp usampler2D marks;
out vec3 pos, edge;
flat out uint role;
void main() {
  vec3 p=position-center;
  pos=vec3(dot(p,right),dot(p,up),dot(p,eye));
  gl_Position=vec4(pos*scale+vec3(pan,0),1.);
  int id=gl_VertexID/3;
  role=texelFetch(marks,ivec2(id%1024,id/1024),0).r;
  int corner=gl_VertexID%3;
  edge=corner==0?vec3(1,0,0):corner==1?vec3(0,1,0):vec3(0,0,1);
}`;
const fs = `#version 300 es
precision highp float;
in vec3 pos, edge;
flat in uint role;
uniform bool wire;
out vec4 color;
void main() {
  vec3 n=normalize(cross(dFdx(pos),dFdy(pos)));
  vec3 base=role==1u?vec3(1.,.37,.16):role==2u?vec3(.07,.81,.95):vec3(.72,.79,.86);
  float diffuse=max(0.,dot(n,normalize(vec3(-.42,.78,.56))));
  float rim=pow(1.-abs(n.z),3.);
  vec3 lit=base*(.54+.47*diffuse+.13*n.z)+vec3(.15,.20,.23)*rim;
  if(wire){
    vec3 d=smoothstep(vec3(0.),fwidth(edge)*1.1,edge);
    lit*=.57+.43*min(min(d.x,d.y),d.z);
  }
  color=vec4(lit,1.);
}`;

export class View {
  constructor(canvas,axis) {
    this.canvas=canvas;
    this.axis=axis.getContext('2d');
    const gl=this.gl=canvas.getContext('webgl2',{antialias:true,alpha:true});
    if (!gl) throw Error('当前浏览器未启用 WebGL2，请开启硬件加速后重新加载。');
    const program=gl.createProgram();
    for (const [type,source] of [[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]) {
      const shader=gl.createShader(type);
      gl.shaderSource(shader,source);gl.compileShader(shader);
      if (!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program,shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    gl.enable(gl.DEPTH_TEST);
    this.u=Object.fromEntries(['center','right','up','eye','scale','pan','wire'].map(
      k=>[k,gl.getUniformLocation(program,k)]));
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.vertexAttribPointer(0,3,gl.FLOAT,false,0,0);
    gl.enableVertexAttribArray(0);
    gl.bindTexture(gl.TEXTURE_2D,gl.createTexture());
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
    this.reset();
    new ResizeObserver(()=>this.request()).observe(canvas);
  }

  reset(az=.6,el=.41) {
    this.az=az;this.el=el;this.zoom=1;this.dx=0;this.dy=0;
    this.request();
  }
  load(mesh,bbox) {
    const gl=this.gl;
    this.mesh=mesh;
    this.center=mul(add(...bbox),.5);
    this.span=Math.max(.0001, Math.hypot(...sub(...bbox)));
    gl.bufferData(gl.ARRAY_BUFFER,mesh.v,gl.STATIC_DRAW);
    const rows=Math.ceil(mesh.areas.length/1024);
    this.bytes=new Uint8Array(rows*1024);
    gl.texImage2D(gl.TEXTURE_2D,0,gl.R8UI,1024,rows,0,gl.RED_INTEGER,gl.UNSIGNED_BYTE,this.bytes);
    this.reset();
    return this.bytes.subarray(0,mesh.areas.length);
  }
  request(repaint=false) {
    this.dirty ||= repaint;
    if (!this.frame) this.frame=requestAnimationFrame(()=>{this.frame=0;this.draw();});
  }
  basis() {
    const {az,el}=this;
    const eye=[Math.sin(az)*Math.cos(el),-Math.cos(az)*Math.cos(el),Math.sin(el)];
    const right=[Math.cos(az),Math.sin(az),0], up=unit(cross(eye,right));
    return {eye,right,up};
  }
  get pixels() {
    return Math.min(this.canvas.clientWidth,this.canvas.clientHeight)*.84*this.zoom/this.span;
  }
  hit(x,y) {
    const {eye,right,up}=this.basis(), rect=this.canvas.getBoundingClientRect();
    const u=(x-rect.left-rect.width/2-this.dx)/this.pixels;
    const w=(rect.top+rect.height/2+this.dy-y)/this.pixels;
    const origin=add(add(this.center,mul(eye,this.span)),add(mul(right,u),mul(up,w)));
    const dir=mul(eye,-1);
    return {hit:pick(this.mesh,origin,dir),dir};
  }
  wheel(x,y,factor) {
    const rect=this.canvas.getBoundingClientRect();
    const next=Math.min(80,Math.max(.12,this.zoom*factor));
    const offset=(1-next/this.zoom);
    this.dx+=(x-rect.left-rect.width/2-this.dx)*offset;
    this.dy+=(y-rect.top-rect.height/2-this.dy)*offset;
    this.zoom=next;
    this.request();
  }
  draw() {
    const {canvas,gl,u}=this;
    const w=canvas.clientWidth,h=canvas.clientHeight, ratio=Math.min(2,devicePixelRatio);
    if (!w || !h) return;
    if (canvas.width!==Math.round(w*ratio)) canvas.width=Math.round(w*ratio);
    if (canvas.height!==Math.round(h*ratio)) canvas.height=Math.round(h*ratio);
    gl.viewport(0,0,canvas.width,canvas.height);
    gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    const {eye,right,up}=this.basis();
    this.drawAxes(eye,right,up);
    if (!this.mesh) return;
    if (this.dirty) {
      gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,1024,this.bytes.length/1024,gl.RED_INTEGER,gl.UNSIGNED_BYTE,this.bytes);
      this.dirty=false;
    }
    gl.uniform3fv(u.center,this.center);
    gl.uniform3fv(u.eye,eye);gl.uniform3fv(u.right,right);gl.uniform3fv(u.up,up);
    gl.uniform2f(u.pan,2*this.dx/w,-2*this.dy/h);
    gl.uniform3f(u.scale,2*this.pixels/w,2*this.pixels/h,-1/this.span);
    gl.uniform1i(u.wire,this.wire?1:0);
    gl.drawArrays(gl.TRIANGLES,0,this.mesh.v.length/3);
  }
  drawAxes(eye,right,up) {
    const ctx=this.axis;
    ctx.setTransform(2,0,0,2,88,88);
    ctx.clearRect(-44,-44,88,88);
    ctx.lineWidth=1.4;ctx.font='bold 10px sans-serif';ctx.textAlign='center';ctx.textBaseline='middle';
    for(const i of [0,1,2].sort((a,b)=>eye[a]-eye[b])) {
      const x=right[i],y=-up[i];
      ctx.strokeStyle=ctx.fillStyle=['#ff9173','#aade83','#65c9ff'][i];
      ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(x*23,y*23);ctx.stroke();
      ctx.fillText('XYZ'[i],x*33,y*33);
    }
  }
}
