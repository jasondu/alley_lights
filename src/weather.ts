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
  const fx=surface(W*2,H*2),canvas=fx.canvas;
  fx.scale(2,2);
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
  // A short trail represents one 1/50 s exposure. Populate more distant
  // slices more densely and leave only occasional out-of-focus foreground drops.
  const bounds = [2.8, 4.1, 5.4, 7, 9.5, 13, 18, 26, 42];
  type Drop = {
    x:number; y:number; threshold:number; variation:number; z:number; trail:number; wind:number;
    anchorX?:number; anchorY?:number; radius?:number;
  };
  const drops: Drop[][] = Array.from({length: 8}, (_, layer) =>
    Array.from({length: 28 + layer*35}, () => ({
      x: random(), y: random(), threshold: random(), variation: .5 + .5*random(),
      z: bounds[layer] + random()*(bounds[layer+1]-bounds[layer]),
      trail: .11 + .08*random(), wind: .025 + .06*random(),
    })));

  // Sample extra drops in front of the lamps, where most visible rainfall
  // occurs. Their scattering still uses the world-space positions of all lamps.
  lamps.forEach((lamp,k) => {
    const [cx,cy]=centers[k];
    const radius=[34,48,66,33,76,42][k];
    for(let j=0;j<125;j++){
      const depthFraction=.55+.42*random();
      const z=Math.max(2.4,lamp[2]*depthFraction);
      const x=(cx*.5+radius*(random()+random()-1))/W;
      drops[Math.min(7, Math.max(0, bounds.findIndex(edge=>edge>z)-1))].push({
        x,y:random(),threshold:random(),variation:.5+.5*random(),z,
        trail:.11+.08*random(),wind:.045+.04*random(),
        anchorX:x*W, anchorY:cy*.5, radius
      });
    }
  });

  // Each sprite contains a soft, tapered shutter trail. Cache the colors and
  // focus profiles so animating drops never needs per-drop blur filters.
  const sprites = new Map<string, HTMLCanvasElement>();
  function streak(warmth: number, defocus: number) {
    const hue = Math.round(clamp(warmth)*8), blur = Math.round(clamp(defocus)*4);
    const key = hue + '/' + blur;
    let sprite = sprites.get(key);
    if (sprite) return sprite;
    const brush = surface(20, 64), data = brush.createImageData(20,64);
    for (let y=0; y<64; y++) for (let x=0; x<20; x++) {
      const t = (y+.5)/64;
      const sigma = (1.1+.48*blur)*(.7+.35*Math.sin(Math.PI*t));
      const alpha = Math.exp(-.5*((x-9.5)/sigma)**2) *
        Math.pow(Math.sin(Math.PI*t), .75) * (.7+.3*t);
      const i = (y*20+x)*4;
      data.data.set([208+47*hue/8, 223-30*hue/8, 238-96*hue/8, 255*alpha], i);
    }
    brush.putImageData(data,0,0);
    sprite = brush.canvas;
    sprites.set(key,sprite);
    return sprite;
  }

  const hits = Array.from({length: 420}, () => ({
    x: random()*W, y: H*(.57+.43*random()), phase: random(), period: .8+1.4*random(),
    size: .7+.6*random(), threshold: random(),
  })).filter(hit => road[sample(hit.x,hit.y)]);

  const still = surface(2*W,2*H), frame = still.createImageData(2*W,2*H);
  let stillKey = '';
  // Camera-space ray integration approximates forward scattering in the local
  // volume around each light. Stop at the first opaque surface along the ray.
  const air = new Float32Array(count);
  const inScatter = lamps.map(() => new Float32Array(count));
  for (let i=0; i<count; i++) {
    const x = i%W, y = Math.floor(i/W);
    const rayX = (x-W/2)/F, rayY = (H/2-y)/F;
    const rayLength = Math.hypot(rayX,rayY,1), distance = depth[i]*rayLength;
    // A near clear zone preserves the shutter and shopfront. Above the
    // skyline a ray spends less of its length in low street-level mist.
    const lowAir = 1/(1+Math.max(0,rayY+.018)*8);
    air[i] = Math.max(0,distance-3.8) * (.25+.75*lowAir);
    for(let k=0;k<lamps.length;k++){
      const [lx,ly,lz] = lamps[k];
      const along = (lx*rayX+ly*rayY+lz)/rayLength;
      const radius = [.29,.43,.62,.36,1.12,.83][k];
      const perp2 = Math.max(0,lx*lx+ly*ly+lz*lz-along*along);
      const spread = Math.sqrt(radius*radius+perp2);
      const integral = (Math.atan((distance-along)/spread)+Math.atan(along/spread))/spread;
      const core = Math.exp(-perp2/(2*radius*radius));
      inScatter[k][i] = integral*radius*(.13*core+.07*Math.exp(-perp2/(10*radius*radius))) +
        .13*(halos[k][4*i]/255);
    }
  }

  function compose(weights: number[], f: number, enabled: boolean, rgb: number[]) {
    const edited = weights.map((v,k)=>({k,delta:v-1})).filter(l=>l.delta!==0);
    const density = .018*f*(.45+.55*f);
    for(let i=0; i<count; i++) {
      const x=i%W, y=Math.floor(i/W);
      const transmit = Math.exp(-density*air[i]);
      // Neutral blue-grey night air plus localized warm and cool lamp scatter.
      const mist = [.026*(1-transmit), .033*(1-transmit), .043*(1-transmit)];
      if(f>0) for(let k=0;k<6;k++){
        const strength = .105*f*weights[k]*inScatter[k][i];
        for(let c=0;c<3;c++) mist[c] += strength*tints[k][c];
      }
      for(let sy=0;sy<2;sy++) for(let sx=0;sx<2;sx++){
        const u=2*x+sx,v=2*y+sy, pos=4*(v*2*W+u);
        const part=4*(v*4*W+u);
        for(let c=0;c<3;c++){
          let linear=srgb[raw[0][pos+c]];
          for(const {k,delta} of edited){
            const layer=raw[k+1];
            linear+=delta*(256*layer[part+c]+layer[part+c+8*W])/65535;
          }
          linear=Math.max(0,linear);
          if(enabled)linear+=(light[i]+reflection[i])*rgb[c];
          frame.data[pos+c]=encode[Math.round(65535*clamp(linear*transmit+mist[c]))];
        }
        frame.data[pos+3]=255;
      }
    }
    still.putImageData(frame,0,0);
  }

  function ripplePass(time:number,r:number){
    // Refract a narrow, expanding annulus of the current illuminated photograph.
    // Ellipse height follows the grazing angle of the water surface.
    for(const hit of hits){
      if(hit.threshold>r)continue;
      const age=(time/hit.period+hit.phase)%1;
      if(age>.58)continue;
      const i=sample(hit.x,hit.y), distance=depth[i];
      const radius=(.006+.22*age)*F/distance*hit.size;
      if(radius<.6)continue;
      const flat=clamp(.86/distance,.12,.38);
      const rx=radius, ry=Math.max(.45,radius*flat);
      const opacity=r*(1-age/.58)**2;
      fx.save();
      fx.beginPath();
      fx.ellipse(hit.x,hit.y,rx,ry,0,0,2*Math.PI);
      fx.ellipse(hit.x,hit.y,Math.max(.1,rx-.9),Math.max(.1,ry-.65),0,0,2*Math.PI);
      fx.clip('evenodd');
      fx.globalAlpha=.62*opacity;
      const left=hit.x-rx-1,top=hit.y-ry-1,w=2*rx+2,h=2*ry+2;
      fx.drawImage(still.canvas,left*2,(top-1.2)*2,w*2,h*2,left,top,w,h);
      fx.restore();
      // A narrow sky reflection on the near edge makes impacts visible even
      // where the pavement has too little texture for the refraction to show.
      fx.beginPath();
      fx.ellipse(hit.x, hit.y, rx, ry, 0, .15*Math.PI, .85*Math.PI);
      fx.strokeStyle = 'rgba(160,180,196,' + .17*opacity + ')';
      fx.lineWidth = .55;
      fx.stroke();
    }
  }

  function drawRain(time:number, r:number, weights:number[], fogLevel:number) {
    ripplePass(time,r);
    for(const layer of drops) for(const d of layer){
      if(d.threshold>r)continue;
      const speed=50*d.trail*F/d.z;
      const drift = d.wind + .013*Math.sin(.53*time+2*d.x);
      const span=d.radius ? d.radius*3 : H+80;
      const travel=(d.y*span+speed*time)%span;
      const y=travel+(d.anchorY===undefined ? -40 : d.anchorY-span*.4);
      const x=d.anchorX===undefined ?
        (d.x*(W+60)+speed*d.wind*time+3*Math.sin(.53*time+2*d.x))%(W+60)-30 :
        d.anchorX+(travel-span*.5)*drift;
      const volumeFade=d.radius ? Math.sin(Math.PI*travel/span)**2 : 1;
      if(y<0||y>=H||x<0||x>=W)continue;
      const edgeFade=clamp((depth[sample(x,y)]-d.z)/.55);
      if(!edgeFade)continue;
      const px=(x-W/2)*d.z/F,py=(H/2-y)*d.z/F,vl=Math.hypot(px,py,d.z);
      // Ambient skylight illuminates the free-falling field even when every
      // local lamp is off. Extra samples around a lamp carry only its lighting.
      const skylight = d.anchorX === undefined ? .24 / (1 + d.z / 18) : 0;
      let power=skylight, warmPower=0;
      for(let k=0;k<6;k++){
        if(!weights[k])continue;
        const pos=lamps[k],dx=px-pos[0],dy=py-pos[1],dz=d.z-pos[2];
        const dist=Math.max(.05,Math.hypot(dx,dy,dz));
        const cosine=-(dx*px+dy*py+dz*d.z)/(dist*vl);
        if(cosine<=0)continue;
        const g=.64;
        const phase=(1-g*g)/(4*Math.PI*(1+g*g-2*g*cosine)**1.5);
        const radiance=weights[k]*phase*[5,9,14,7,32,21][k]/(1+.6*dist*dist);
        power+=radiance;
        warmPower+=radiance*(k===1||k===3||k===4?1:0);
      }
      if(power<.002)continue;
      const defocus=clamp(3*Math.abs(1/d.z-1/6));
      const opacity=volumeFade*edgeFade*d.variation*(1-Math.exp(-power*2))*
        (.48+.30*r)/(1+1.8*defocus)*Math.exp(-.016*fogLevel*d.z);
      if(opacity<.008)continue;
      const length=d.trail*F/d.z, width=(.90+1.15*defocus)*5.2;
      fx.save();fx.translate(x,y);fx.rotate(-drift);fx.globalAlpha=opacity;
      fx.drawImage(streak(warmPower/power,defocus),-width/2,-length/2,width,length);
      fx.restore();
    }
  }

  function paint(ms:number){
    raf=0;
    const r=Number(rain.value), f=Number(fog.value), enabled=orb.checked;
    canvas.hidden=!(r||f||enabled);canvas.style.pointerEvents=enabled?'auto':'none';
    if(canvas.hidden)return;
    if(r && ms-lastTime<30){queue();return;}
    lastTime=ms;
    const key=ox+','+oy;
    if(enabled && key!==lastKey){shadeOrb();lastKey=key;}
    const weights=levels();
    const signature=[f,...weights,enabled?key+color.value:''].join('|');
    if(signature!==stillKey){
      const rgb=[1,3,5].map(i=>srgb[parseInt(color.value.slice(i,i+2),16)]);
      compose(weights,f,enabled,rgb);
      stillKey=signature;
    }
    fx.drawImage(still.canvas,0,0,W,H);
    if(enabled){
      const glow=fx.createRadialGradient(ox,oy,0,ox,oy,24);
      glow.addColorStop(0,'#ffffff');glow.addColorStop(.18,'#ffffff');glow.addColorStop(.24,color.value);
      glow.addColorStop(.46,color.value+'55');glow.addColorStop(1,color.value+'00');
      fx.fillStyle=glow;fx.fillRect(ox-24,oy-24,48,48);
    }
    if(r){drawRain(ms/1000,r,weights,f);queue();}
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
