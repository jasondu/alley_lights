import type { DataTexture } from 'three/webgpu';

const W=768, H=432, F=W*35/36;
const clamp=(x:number,a=0,b=1)=>Math.min(b,Math.max(a,x));
const centers=[[518,380],[625,364],[785,480],[671,110],[1117,255],[1208,376]];
const tints=[[1,.8,.75],[1,.66,.32],[.8,.88,1],[1,.52,.2],[1,.45,.13],[.78,1,.88]];
const srgb=Float32Array.from({length:256},(_,i)=>i<11?i/3294.6:((i/255+.055)/1.055)**2.4);
const encode=Uint8Array.from({length:65536},(_,i)=>Math.round(255*(i/65535<=.0031308?12.92*i/65535:1.055*(i/65535)**(1/2.4)-.055)));
function surface(w=W,h=H){
  const canvas=document.createElement('canvas');canvas.width=w;canvas.height=h;
  return canvas.getContext('2d',{willReadFrequently:true})!;
}
export async function weather(images:DataTexture[], levels:()=>number[]) {
  const map=await createImageBitmap(await (await fetch(import.meta.env.BASE_URL+'Image/geometry.png')).blob());
  const temp=surface(2*W,H);temp.drawImage(map,0,0,2*W,H);map.close();
  const pixels=temp.getImageData(0,0,2*W,H).data;
  const count=W*H, depth=new Float32Array(count), normals=new Float32Array(count*3);
  const world=new Float32Array(count*3), road=new Uint8Array(count);
  const base=new Float32Array(count*3), layers=images.slice(1).map(()=>new Float32Array(count*3));
  const raw=images.map(image=>image.image.data as Uint8Array);
  for(let i=0;i<count;i++){
    const x=i%W,y=Math.floor(i/W), j=(y*W*2+x)*4;
    const z=depth[i]=1/Math.max(1/80,.00111464328*pixels[j+4*W]-.029328814);
    const n=[pixels[j]/127.5-1,pixels[j+1]/127.5-1,1-pixels[j+2]/127.5];
    const len=Math.hypot(...n)||1;
    world.set([(x-W/2)*z/F,(H/2-y)*z/F,z],3*i);
    road[i]=Number(n[1]/len>.62 && y>250);
    for(let c=0;c<3;c++){
      normals[3*i+c]=n[c]/len;
      base[3*i+c]=srgb[raw[0][(y*2*1536+x*2)*4+c]];
      layers.forEach((l,k)=>{
        const at=(y*2*3072+x*2)*4+c;
        l[3*i+c]=(raw[k+1][at]*256+raw[k+1][at+1536*4])/65535;
      });
    }
  }
  // Preblur each extracted light independently for illuminated mist.
  const halos=layers.map(layer=>{
    const mask=surface(), blurred=surface(), data=mask.createImageData(W,H);
    for(let i=0;i<count;i++){
      const lum=.2126*layer[3*i]+.7152*layer[3*i+1]+.0722*layer[3*i+2];
      data.data[4*i]=data.data[4*i+1]=data.data[4*i+2]=255*Math.sqrt(lum);
      data.data[4*i+3]=255;
    }
    mask.putImageData(data,0,0);blurred.filter='blur(12px)';blurred.drawImage(mask.canvas,0,0);
    return blurred.getImageData(0,0,W,H).data;
  });
  const scene=document.querySelector<HTMLElement>('#scene')!;
  const fx=surface(),canvas=fx.canvas;
  canvas.className='atmosphere';canvas.hidden=true;scene.append(canvas);
  const orb=document.querySelector<HTMLInputElement>('#orb')!;
  const color=document.querySelector<HTMLInputElement>('#orbColor')!;
  const rain=document.querySelector<HTMLInputElement>('#rain')!;
  const fog=document.querySelector<HTMLInputElement>('#fog')!;
  let ox=.66*W,oy=.57*H,lastKey='',lastTime=0,raf=0;
  const light=new Float32Array(count), reflection=new Float32Array(count);
  const sample=(x:number,y:number)=>Math.round(clamp(y,0,H-1))*W+Math.round(clamp(x,0,W-1));
  function shadeOrb(){
    const oz=Math.max(1,Math.min(depth[sample(ox,oy)]-.55,12));
    const lx=(ox-W/2)*oz/F,ly=(H/2-oy)*oz/F;
    for(let i=0;i<count;i++){
      const j=3*i, px=world[j],py=world[j+1],pz=world[j+2];
      const dx=lx-px,dy=ly-py,dz=oz-pz,dist=Math.max(.01,Math.hypot(dx,dy,dz));
      const ax=dx/dist,ay=dy/dist,az=dz/dist,vl=Math.hypot(px,py,pz);
      const vx=-px/vl,vy=-py/vl,vz=-pz/vl;
      const nx=normals[j],ny=normals[j+1],nz=normals[j+2];
      const nl=Math.max(0,nx*ax+ny*ay+nz*az),nv=Math.max(.01,nx*vx+ny*vy+nz*vz);
      const hl=Math.max(.001,Math.hypot(ax+vx,ay+vy,az+vz));
      const nh=clamp((nx*(ax+vx)+ny*(ay+vy)+nz*(az+vz))/hl);
      const vh=clamp((vx*(ax+vx)+vy*(ay+vy)+vz*(az+vz))/hl);
      const rough=road[i]?.09:.52, a2=rough**4,k=(rough+1)**2/8;
      const D=a2/(Math.PI*(nh*nh*(a2-1)+1)**2);
      const spec=D*(.04+.96*(1-vh)**5)/(4*(nv*(1-k)+k)*(nl*(1-k)+k));
      let visibility=1;
      if(nl>0 && dist<18){
        for(let s=1;s<=18;s++){
          const t=s/19,z=pz+t*dz;
          const u=W/2+F*(px+t*dx)/z,v=H/2-F*(py+t*dy)/z;
          if(u<0||u>=W||v<0||v>=H)break;
          const gap=z-depth[sample(u,v)];
          if(gap>.12+.018*z && gap<1.5){visibility=.16;break;}
        }
      }
      light[i]=visibility*nl*(.28+Math.min(5,spec))*5/(1+dist*dist);
      const rx=i%W-ox,ry=Math.floor(i/W)-oy;
      reflection[i]=road[i]&&ry>0 ? Math.exp(-rx*rx/(70+.13*ry)-((ry-72)/56)**2)*(.18+1.4*base[j]) : 0;
    }
  }
  const lamps=centers.map(([x,y])=>{const p=sample(x/2,y/2)*3;return world.slice(p,p+3);});
  let seed=12345;
  const random=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296);
  const drops=Array.from({length:8},(_,layer)=>Array.from({length:190},()=>({
    u:random()*W,v:random()*H,z:1.4+(layer+random())**1.7*.62,length:.11+.08*random()
  })));
  const frame=fx.createImageData(W,H);
  function paint(ms:number){
    raf=0;
    const r=Number(rain.value), f=Number(fog.value), enabled=orb.checked;
    canvas.hidden=!(r||f||enabled);canvas.style.pointerEvents=enabled?'auto':'none';
    if(canvas.hidden)return;
    if(r && ms-lastTime<50){queue();return;}
    lastTime=ms;
    const key=ox+','+oy;
    if(enabled && key!==lastKey){shadeOrb();lastKey=key;}
    const rgb=[1,3,5].map(i=>srgb[parseInt(color.value.slice(i,i+2),16)]);
    const weights=levels(),time=ms/1000;
    for(let i=0;i<count;i++){
      const x=i%W,y=Math.floor(i/W);
      // Animated capillary ripples perturb only wet road samples.
      const warp=road[i]&&r ? sample(x+r*1.8*Math.sin(y*.84+time*4+Math.sin(x*.18)),y+r*1.3*Math.cos(x*.34+y*.21-time*5)):i;
      const fogMix=f ? 1-Math.exp(-.043*f*depth[i]):0;
      for(let c=0;c<3;c++){
        let value=base[warp*3+c], haze=[.085,.098,.115][c];
        for(let k=0;k<6;k++){
          value+=(weights[k]-1)*layers[k][warp*3+c];
          if(f)haze+=weights[k]*halos[k][4*i]/255*tints[k][c]*1.1;
        }
        value=Math.max(0,value);
        if(enabled)value+=(light[i]+reflection[i])*rgb[c];
        frame.data[i*4+c]=encode[Math.round(clamp(value*(1-fogMix)+haze*fogMix)*65535)];
      }
      frame.data[4*i+3]=255;
    }
    fx.putImageData(frame,0,0);
    if(enabled){
      const glow=fx.createRadialGradient(ox,oy,0,ox,oy,24);
      glow.addColorStop(0,'#ffffff');glow.addColorStop(.18,'#ffffff');glow.addColorStop(.24,color.value);
      glow.addColorStop(.46,color.value+'55');glow.addColorStop(1,color.value+'00');
      fx.fillStyle=glow;fx.fillRect(ox-24,oy-24,48,48);
    }
    if(r)for(const layer of drops)for(const d of layer.slice(0,Math.round(r*layer.length))){
      const y=(d.v+time*(d.length*50)*F/d.z)%(H+55)-25,x=(d.u+time*7)%W;
      if(y<0 || y>=H || d.z>=depth[sample(x,y)])continue;
      const px=(x-W/2)*d.z/F,py=(H/2-y)*d.z/F,vl=Math.hypot(px,py,d.z);
      const scatter=[0,0,0];
      lamps.forEach((pos,k)=>{
        const dx=px-pos[0],dy=py-pos[1],dz=d.z-pos[2],dist=Math.max(.05,Math.hypot(dx,dy,dz));
        const cosine=-(dx*px+dy*py+dz*d.z)/(dist*vl);
        if(cosine<=0)return;
        const g=.72,phase=(1-g*g)/(4*Math.PI*(1+g*g-2*g*cosine)**1.5);
        const power=weights[k]*phase*160/(2+dist*dist);
        for(let c=0;c<3;c++)scatter[c]+=power*tints[k][c];
      });
      const peak=Math.max(...scatter);if(peak<.002)continue;
      const blur=Math.abs(1/d.z-1/6)*5;
      fx.strokeStyle='rgba('+scatter.map(v=>Math.round(255*Math.sqrt(v/peak))).join(',')+','+clamp(peak/(1+blur),0,.75)+')';
      fx.lineWidth=.55+blur;fx.filter=blur>.35?'blur('+blur.toFixed(1)+'px)':'none';
      fx.beginPath();fx.moveTo(x,y);fx.lineTo(x-.4,y+d.length*F/d.z);fx.stroke();
    }
    fx.filter='none';if(r)queue();
  }
  function queue(){if(!raf)raf=requestAnimationFrame(paint);}
  function drag(e:PointerEvent){
    const rect=canvas.getBoundingClientRect(),scale=Math.min(rect.width/W,rect.height/H);
    ox=clamp((e.clientX-rect.left-(rect.width-W*scale)/2)/scale,0,W-1);
    oy=clamp((e.clientY-rect.top-(rect.height-H*scale)/2)/scale,0,H-1);queue();
  }
  canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag(e);};
  canvas.onpointermove=e=>{if(canvas.hasPointerCapture(e.pointerId))drag(e);};
  for(const el of [orb,color,rain,fog])el.addEventListener('input',queue);
  return queue;
}
