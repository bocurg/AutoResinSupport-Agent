import {indexMesh} from './geometry.js';

self.onmessage = e => {
  try {
    const mesh = indexMesh(new Float32Array(e.data));
    const buffers = Object.values(mesh).filter(ArrayBuffer.isView).map(x=>x.buffer);
    self.postMessage(mesh, buffers);
  } catch (error) {
    self.postMessage({error:error.message});
  }
};
