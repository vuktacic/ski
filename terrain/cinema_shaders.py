"""GLSL for the cinematic renderer. Every sub-frame is a full image: averaging many of them, each at a
slightly different time, lens position and sun position, gives motion blur, defocus and soft shadows."""

NOISE = """
float hash(vec2 p){vec3 a=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));a+=dot(a,a.yzx+33.33);return fract((a.x+a.y)*a.z);}
vec3 hash3(vec2 p){vec3 a=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));a+=dot(a,a.yxz+33.33);return fract((a.xxy+a.yzz)*a.zyx);}
// Value noise in x, its slope in yz.
vec3 noised(vec2 p){
 vec2 i=floor(p),f=fract(p),u=f*f*f*(f*(f*6.-15.)+10.),du=30.*f*f*(f*(f-2.)+1.);
 float a=hash(i),b=hash(i+vec2(1,0)),c=hash(i+vec2(0,1)),d=hash(i+vec2(1,1));
 return vec3(a+(b-a)*u.x+(c-a)*u.y+(a-b-c+d)*u.x*u.y,du*(vec2(b-a,c-a)+(a-b-c+d)*u.yx));
}
"""

GROUND_VERT = """#version 430
in vec3 position,normal;
uniform mat4 vp;
out vec3 world,n;
void main(){world=position;n=normal;gl_Position=vp*vec4(position,1);}
"""
TREE_VERT = """#version 430
in vec3 position,normal;in float shade;
in vec3 base;in vec2 size;in vec2 vary;
uniform mat4 vp;uniform float time;
out vec3 world,n;out float open_,tint,tall;
void main(){
 float c=cos(vary.x),s=sin(vary.x);mat2 r=mat2(c,s,-s,c);
 vec3 q=position*vec3(size.y,size.y,size.x);
 q.xy=r*q.xy;
 float sway=.0035*size.x*position.z*position.z;
 q.xy+=sway*vec2(sin(time*1.1+vary.x*7.),sin(time*.83+vary.x*11.));
 world=base+q;n=vec3(r*normal.xy,normal.z);
 open_=shade;tint=vary.y;tall=position.z;
 gl_Position=vp*vec4(world,1);
}
"""
ACTOR_VERT = """#version 430
in vec3 position,normal,colour;in vec2 look;in vec3 bone,weight;
uniform mat4 bones[17];uniform mat4 vp;uniform float time,flutter;
out vec3 world,n,rgb,rest;out vec2 mat_;
void main(){
 mat4 m=bones[int(bone.x)]*weight.x+bones[int(bone.y)]*weight.y+bones[int(bone.z)]*weight.z;
 vec3 p=position;
 if(look.x<.5){ // loose cloth ripples in the wind
  float w=sin(p.x*38.+time*41.)*sin(p.z*46.-time*53.+p.y*31.);
  p+=normal*w*flutter;
 }
 vec4 q=m*vec4(p,1);
 world=q.xyz;n=mat3(m)*normal;rgb=colour;rest=position;mat_=look;
 gl_Position=vp*q;
}
"""
DEPTH_FRAG = "#version 430\nvoid main(){}"

LIGHT = NOISE + """
uniform vec3 eye,sunDir,sunColour;
uniform vec3 ambient[9];
uniform mat4 maps[4];
uniform vec4 texels; // metres per texel of each map
uniform vec4 spans; // metres of depth covered by each map
uniform sampler2D shade0,shade1,shade2,shade3; // skier, near trees, whole line, region
uniform sampler2D skyTable;
uniform int salt;
const float SUN_RADIUS=.0075;
vec3 skylight(vec3 N){
 return max(vec3(0),ambient[0]*.282095+.488603*(ambient[1]*N.y+ambient[2]*N.z+ambient[3]*N.x)
 +1.092548*(ambient[4]*N.x*N.y+ambient[5]*N.y*N.z+ambient[7]*N.x*N.z)
 +ambient[6]*.315392*(3.*N.z*N.z-1.)+ambient[8]*.546274*(N.x*N.x-N.y*N.y));
}
vec3 sky(vec3 d){
 float e=asin(clamp(d.z,-1.,1.))/1.5707963;
 return textureLod(skyTable,vec2(atan(d.x,d.y)/6.2831853,.5+.5*sign(e)*sqrt(abs(e))*(191./192.)),0.).rgb;
}
float tap(sampler2D t,int k,vec3 p,vec2 r,float bias,out bool inside){
 vec3 v=(maps[k]*vec4(p,1)).xyz*.5+.5;
 inside=all(lessThan(abs(v.xy-.5),vec2(.494)))&&v.z<1.&&v.z>0.;
 if(!inside)return 1.;
 float here=v.z*spans[k]-bias;
 // Penumbra: the farther the blocker, the wider the search, as with the real sun disc.
 float first=here-textureLod(t,v.xy+r*texels[k]*1.5/(texels[k]*float(textureSize(t,0).x)),0.).r*spans[k];
 float far=clamp(first,0.,160.)*SUN_RADIUS+texels[k]*.7;
 return textureLod(t,v.xy+r*far/(texels[k]*float(textureSize(t,0).x)),0.).r*spans[k]<here?0.:1.;
}
float sunlight(vec3 p,vec3 N,vec2 xi){
 vec2 r=sqrt(xi.x)*vec2(cos(6.2831853*xi.y),sin(6.2831853*xi.y));
 float slope=clamp(sqrt(1.-pow(max(dot(N,sunDir),.06),2.))/max(dot(N,sunDir),.06),0.,9.);
 bool in0,in1,in2,in3;
 float s=tap(shade0,0,p+N*.004,r,.004+texels.x*slope,in0);
 float a=tap(shade1,1,p+N*.03,r,.03+texels.y*slope,in1);
 if(in1)return s*a;
 a=tap(shade2,2,p+N*.15,r,.15+texels.z*slope,in2);
 if(in2)return s*a;
 return s*tap(shade3,3,p+N*4.,r,6.+texels.w*slope,in3);
}
vec2 dither(vec2 pixel){ // a fresh, well spread pair per pixel and sub-frame
 float a=fract(52.9829189*fract(dot(pixel,vec2(.06711056,.00583715))));
 float b=fract(52.9829189*fract(dot(pixel.yx+vec2(47.,17.),vec2(.06711056,.00583715))));
 return fract(vec2(a,b)+float(salt)*vec2(.7548776662,.5698402910));
}
vec3 specular(vec3 N,vec3 V,vec3 L,float rough,vec3 f0){
 vec3 H=normalize(V+L);float a=rough*rough,nh=max(dot(N,H),0.),nl=max(dot(N,L),0.),nv=max(dot(N,V),.03);
 float d=nh*nh*(a*a-1.)+1.,k=a*.5;
 return (f0+(1.-f0)*pow(1.-max(dot(V,H),0.),5.))*a*a/(3.14159*d*d)*nl/(4.*(nl*(1.-k)+k)*(nv*(1.-k)+k));
}
layout(location=0) out vec4 frag;
"""

GROUND_FRAG = """#version 430
in vec3 world,n;
uniform vec3 skier;
uniform int distant;
uniform float ink;
uniform sampler2D marks,ruts,shelter,mask;
""" + LIGHT + """
float keep(float wave,float foot){return 1.-smoothstep(.18,.5,foot/wave);}
// Slope of the invented snow relief, metres per metre, and a crust measure in z.
vec3 relief(vec2 p,float foot){
 vec3 patch_=noised(p*.021+7.),b;vec2 g=vec2(0);
 float crust=smoothstep(.42,.72,patch_.x);
 b=noised(p*.16);g+=.11*b.yz*keep(6.,foot);
 b=noised(p*.62+11.);g+=.065*b.yz*keep(1.6,foot);
 // Wind ridges: long, asymmetric, warped, strongest in patches.
 vec2 wind=normalize(vec2(.83,-.56)),across=vec2(-wind.y,wind.x);
 vec2 q=vec2(dot(p,wind)*.42,dot(p,across)*2.1);
 vec3 warp=noised(p*.55+31.);q.y+=1.5*warp.x;q.x+=.8*warp.y;
 b=noised(q);float ridge=(.35+.9*crust)*keep(.55,foot);
 g+=.17*ridge*(b.y*.42*wind+b.z*across)*(b.x>.5?1.25:.75);
 b=noised(p*1.9+3.);g+=.10*b.yz*keep(.5,foot);
 b=noised(mat2(.8,.6,-.6,.8)*p*5.3);g+=.11*(mat2(.8,-.6,.6,.8)*b.yz)*keep(.19,foot)*(.6+crust);
 b=noised(p*17.);g+=.12*b.yz*keep(.06,foot);
 b=noised(p*61.);g+=.10*b.yz*keep(.017,foot);
 return vec3(g,crust);
}
void main(){
 vec3 N=normalize(n),V=eye-world;float dist=length(V);V/=dist;
 float foot=length(fwidth(world));
 vec2 xi=dither(gl_FragCoord.xy);
 vec3 albedo=vec3(.86,.88,.905);float snow=1.,open_=1.,trench=0.;vec4 paint=vec4(0);
 vec3 G=N;
 if(distant==0){
  vec3 r=relief(world.xy,foot);
  float steep=smoothstep(.62,.50,N.z+.25*(noised(world.xy*.09).x-.5));
  G=normalize(N-vec3(r.xy,0)*(1.-.4*steep));
  vec2 at=(world.xy-skier.xy)/64.+.5;
  if(all(lessThan(abs(at-.5),vec2(.495)))){
   vec2 e=vec2(1./4096.,0);
   vec2 cut=vec2(texture(ruts,at+e).r-texture(ruts,at-e).r,texture(ruts,at+e.yx).r-texture(ruts,at-e.yx).r)/(2.*64./4096.);
   trench=texture(ruts,at).r;
   G=normalize(G-vec3(clamp(cut,-1.4,1.4),0)*keep(.10,foot*.6));
  }
  at=(world.xy-skier.xy)/96.+.5;
  if(ink>0.&&all(lessThan(abs(at-.5),vec2(.499))))paint=texture(marks,at)*ink;
  albedo*=1.-.05*r.z*noised(world.xy*.8).x;
  float rock=noised(world.xy*.7).x*.6+noised(world.xy*3.1).x*.4;
  albedo=mix(albedo,mix(vec3(.05,.048,.045),vec3(.17,.155,.14),rock),steep*smoothstep(.35,.6,rock));
  snow=1.-steep;
  open_=1.-.62*texture(shelter,world.xy/5000.+.5).r;
  // Contact darkening where the skis press in.
  float d2=dot(world.xy-skier.xy,world.xy-skier.xy);open_*=1.-.30*exp(-d2*1.9);
 }else{
  float z=world.z,wob=z+900.*(noised(world.xy*.0021).x*.6+noised(world.xy*.009).x*.4-.5);
  float fine=noised(world.xy*.021).x*.55+noised(world.xy*.06).x*.45;
  float white=smoothstep(900.,1450.,wob)*smoothstep(.72,.98,N.z+.3*fine);
  float dust=smoothstep(450.,1000.,wob)*smoothstep(.3,.7,fine);
  albedo=mix(mix(vec3(.020,.032,.027),vec3(.17,.20,.21),dust),albedo,white);
  snow=white;
  G=normalize(N-vec3(noised(world.xy*.021).yz*.5+noised(world.xy*.06).yz*.35,0)*keep(17.,foot));
  if(z<1.5){albedo=vec3(.010,.022,.030);G=vec3(0,0,1);snow=0.;}
 }
 float light=sunlight(world,N,xi),NL=dot(G,sunDir);
 // Snow scatters light sideways, so its terminator is soft and slightly blue-shadowed.
 vec3 wrap=mix(vec3(0),vec3(.10,.13,.17),snow);
 vec3 direct=sunColour*light*max(vec3(0),(NL+wrap)/((1.+wrap)*(1.+wrap)))*smoothstep(-.06,.10,dot(N,sunDir)+.06);
 vec3 c=albedo/3.14159*(direct+skylight(G)*open_*(1.-.25*clamp(-trench*12.,0.,1.)));
 vec3 L=sunDir;
 if(snow>.05){
  c+=snow*sunColour*light*specular(G,V,L,.52,vec3(.03));
  // Glints: sparse facets that catch the sun, resolved only close to the lens.
  if(distant==0&&dist<45.){
   float s=exp2(ceil(log2(max(.012,foot*1.6))));vec2 q=world.xy/s,cell=floor(q);vec3 h=hash3(cell);
   vec3 facet=normalize(N+.9*(h*2.-1.));
   float fire=smoothstep(.9965,.9995,dot(facet,normalize(V+L)));
   float speck=smoothstep(.17,.05,length(fract(q)-.3-.4*h.yx));
   c+=snow*sunColour*light*fire*speck*1.6*smoothstep(45.,8.,dist);
  }
 }
 if(distant==1&&world.z<1.5)c+=sky(reflect(-V,G))*(.02+.98*pow(1.-max(dot(G,V),0.),5.))+sunColour*light*specular(G,V,L,.28,vec3(.02));
 if(paint.a>.001){ // graphics: half painted on the snow, half self-lit so they read in shade
  vec3 pigment=pow(paint.rgb/paint.a,vec3(2.2));
  c=mix(c,pigment*(.55+.45*(direct+skylight(G)*open_)/3.14159),pow(paint.a,.55));
 }
 frag=vec4(c,1);
}
"""

TREE_FRAG = """#version 430
in vec3 world,n;in float open_,tint,tall;
""" + LIGHT + """
void main(){
 vec3 V=normalize(eye-world),N=normalize(n);
 if(dot(N,V)<0.)N=mix(-N,N,.35);N=normalize(N);
 float a=noised(world.xy*2.3+world.z*1.7).x*.6+noised(world.xz*7.+world.y*5.).x*.4;
 float load=smoothstep(.36,.62,a+.30*(N.z-.45)+.10*(tint-.5)+.12*(open_-.7))*smoothstep(-.05,.45,N.z);
 vec3 needle=mix(vec3(.010,.022,.013),vec3(.028,.044,.024),tint)*(.7+.6*a);
 vec3 albedo=mix(needle,vec3(.80,.83,.87),load);
 float light=sunlight(world,N,dither(gl_FragCoord.xy));
 float NL=dot(N,sunDir),through=max(0.,dot(-V,sunDir));
 vec3 c=albedo/3.14159*(sunColour*light*max(0.,NL*.85+.15)+skylight(N)*open_*(.45+.55*tall));
 // Low sun glowing through needles and thin snow around the edge of a crown.
 c+=light*sunColour*mix(vec3(.10,.10,.035),vec3(.30,.27,.22),load)*pow(through,5.)*open_*.32;
 frag=vec4(c,1);
}
"""

ACTOR_FRAG = """#version 430
in vec3 world,n,rgb,rest;in vec2 mat_;
""" + LIGHT + """
void main(){
 vec3 V=normalize(eye-world),N=normalize(n),L=sunDir;float NV=max(dot(N,V),0.);
 int kind=int(mat_.x+.5);float open_=mat_.y;
 float foot=length(fwidth(rest));
 vec3 albedo=rgb;float rough=.62;vec3 f0=vec3(.035);float sheen=0.;
 if(kind==0){ // woven shell: fine creases and a soft edge sheen
  vec2 q=rest.xz*vec2(1.,.8)+rest.y*vec2(.7,.5);
  vec3 a=noised(q*26.),b=noised(q*63.+9.),w=noised(q*900.);
  float k=1.-smoothstep(.006,.03,foot);
  N=normalize(N+k*vec3(a.y*.11+b.y*.07,a.z*.05,a.z*.11+b.z*.07));
  albedo*=.92+.12*a.x+.05*(w.x-.5);rough=.58;sheen=.55;
 }else if(kind==1)rough=.33;
 else if(kind==2){rough=.09;f0=vec3(.62,.30,.09);albedo*=.05;}
 else if(kind==3)rough=.5;
 else if(kind==4){rough=.24;f0=vec3(.045);}
 else {rough=.30;f0=vec3(.45);albedo*=.35;}
 float light=sunlight(world,N,dither(gl_FragCoord.xy)),NL=dot(N,L);
 vec3 c=albedo/3.14159*(sunColour*light*max(0.,NL)+skylight(N)*open_);
 c+=sunColour*light*specular(N,V,L,rough,f0)*open_;
 vec3 R=reflect(-V,N),F=f0+(max(vec3(1.-rough),f0)-f0)*pow(1.-NV,5.);
 c+=F*mix(skylight(R)/3.14159,sky(R),1.-smoothstep(.1,.5,rough))*open_*(kind==0?.5:1.);
 c+=sheen*albedo*pow(1.-NV,3.)*(sunColour*light*max(0.,NL+.35)*.35+skylight(N)*.25)*open_;
 frag=vec4(c,1);
}
"""

SCREEN_VERT = """#version 430
in vec2 at;out vec2 uv;void main(){uv=at*.5+.5;gl_Position=vec4(at,0,1);}
"""

# Marches each view ray through haze lit by the shadowed sun, so tree shadows carve visible shafts.
HAZE_FRAG = """#version 430
in vec2 uv;
uniform sampler2D colour,depth;
uniform vec3 ahead,acrossX,acrossY; // ray per metre of view depth, sheared through the lens sample
uniform vec2 range;
uniform float mist,floor_,focus;
""" + LIGHT + """
const vec3 RAYLEIGH=vec3(5.8e-6,13.5e-6,33.1e-6);
float hg(float c,float g){return (1.-g*g)/(12.56637*pow(1.+g*g-2.*g*c,1.5));}
float open3(vec3 p){
 bool in_;float a=tap(shade1,1,p,vec2(0),.05,in_);if(in_)return a;
 a=tap(shade2,2,p,vec2(0),.3,in_);if(in_)return a;
 return tap(shade3,3,p,vec2(0),8.,in_);
}
void main(){
 float z=textureLod(depth,uv,0.).r;
 bool space=z>=.9999999;
 vec3 ray=ahead+(uv.x*2.-1.)*acrossX+(uv.y*2.-1.)*acrossY;
 float away=range.x*range.y/(range.y-z*(range.y-range.x)),reach=length(ray)*away;ray=normalize(ray);
 vec3 c;
 if(space){
  c=sky(ray);float s=dot(ray,sunDir);
  c+=sunColour*(smoothstep(.99994,.99998,s)*60.+.10*pow(max(s,0.),900.)+.02*pow(max(s,0.),90.));
  reach=30000.;
 }else c=textureLod(colour,uv,0.).rgb;
 reach=min(reach,30000.);
 vec2 xi=dither(gl_FragCoord.xy);
 float mu=dot(ray,sunDir);
 float mie=.80*hg(mu,.72)+.20*hg(mu,-.15),ray_=.0596831*(1.+mu*mu);
 vec3 glow=skylight(vec3(0,0,1))/3.14159*.62,through=vec3(1),add=vec3(0);
 const int STEPS=11;float last=0.;
 for(int i=0;i<STEPS;i++){
  float u=(float(i)+1.)/float(STEPS),next=reach*pow(u,2.6),dt=next-last,t=last+dt*xi.x;last=next;
  vec3 p=eye+ray*t;
  float low=exp(-max(p.z-floor_,-60.)/210.),bank=.65+.7*noised(p.xy*.006+p.z*.011).x;
  float air=1.6e-5*exp(-p.z/1400.)+mist*low*bank;
  vec3 molecules=space?vec3(0):RAYLEIGH*exp(-p.z/8000.);
  if(space)air=mist*low*bank;
  vec3 sigma=molecules+air,step_=exp(-sigma*dt);
  vec3 source=(sunColour*open3(p)*(molecules*ray_+air*mie)+glow*sigma*.95)/max(sigma,vec3(1e-9));
  add+=through*(1.-step_)*source;through*=step_;
 }
 c=c*through+add;
 // Signed blur target: how far this pixel is from the focal plane.
 float blur=abs(1./focus-1./max(away,.5));
 frag=vec4(min(c,vec3(14.)),space?1./focus:blur);
}
"""

# The lens sub-samples leave gaps between their copies: fill each with a small disc.
FILL_FRAG = """#version 430
in vec2 uv;
uniform sampler2D sum_;uniform float scale,gap;uniform vec2 pixel;
layout(location=0) out vec4 frag;
void main(){
 vec4 c=texture(sum_,uv)*scale;float r=min(c.a*gap,7.);
 if(r<.6){frag=vec4(c.rgb,1);return;}
 vec3 total=c.rgb;float w=1.;
 for(int i=1;i<24;i++){
  float a=2.39996*float(i),d=sqrt(float(i)/24.)*r;
  vec4 s=texture(sum_,uv+vec2(cos(a),sin(a))*d*pixel)*scale;
  float k=smoothstep(d-1.,d+.5,s.a*gap);total+=s.rgb*k;w+=k;
 }
 frag=vec4(total/w,1);
}
"""

BLOOM_FRAG = """#version 430
in vec2 uv;uniform sampler2D source;uniform vec2 pixel;
layout(location=0) out vec4 frag;
void main(){
 vec3 c=vec3(0);
 for(int y=-1;y<2;y++)for(int x=-1;x<2;x++)c+=texture(source,uv+vec2(x,y)*pixel).rgb*(2.-abs(float(x)))*(2.-abs(float(y)))/16.;
 frag=vec4(c,1);
}
"""

GRADE_FRAG = """#version 430
in vec2 uv;
uniform sampler2D image,glow;uniform float exposure,seed;uniform int levels;
layout(location=0) out vec4 frag;
vec3 agx(vec3 v){
 const mat3 a=mat3(.842479062253094,.0423282422610123,.0423756549057051,.0784335999999992,.878468636469772,.0784336,
  .0792237451477643,.0791661274605434,.879142973793104);
 v=a*v;v=clamp((log2(max(v,1e-10))+12.47393)/16.5,0.,1.);
 vec3 x=v*v,y=x*x;
 return 15.5*y*x-40.14*y*v+31.96*y-6.868*x*v+.4298*x+.1191*v-.00232;
}
vec3 agxOut(vec3 v){
 const mat3 a=mat3(1.19687900512017,-.0528968517574562,-.0529716355144438,-.0980208811401368,1.15190312990417,-.0980434501171241,
  -.0990297440797205,-.0989611768448433,1.15107367264116);
 return a*v;
}
float grain(vec2 p){vec3 a=fract(vec3(p.xyx)*.1031);a+=dot(a,a.yzx+33.33);return fract((a.x+a.y)*a.z);}
void main(){
 vec3 c=texture(image,uv).rgb,b=vec3(0);float w=0.;
 for(int i=1;i<levels;i++){float k=pow(.80,float(i));b+=k*textureLod(glow,uv,float(i)).rgb;w+=k;}
 c=mix(c,b/w,.075)*exposure;
 vec2 q=uv-.5;c*=1.-.55*pow(dot(q,q),1.25);
 c=agx(c);
 float l=dot(c,vec3(.2126,.7152,.0722));
 c=pow(max(c,0.),vec3(1.17));c=l+(c-l)*1.22; // a little more contrast and colour
 c=agxOut(max(c,0.));
 c+=(grain(gl_FragCoord.xy+seed*vec2(5.3,9.7))-.5)*.011;
 frag=vec4(clamp(c,0.,1.),1);
}
"""

RUT_VERT = """#version 430
in vec3 point;in float side;uniform float half_;out float u;out float deep;
void main(){u=side;deep=point.z;gl_Position=vec4(point.xy/half_,0,1);}
"""
RUT_FRAG = """#version 430
in float u;in float deep;layout(location=0) out float frag;
void main(){float a=abs(u);frag=deep*(-1.3*(1.-smoothstep(.40,.62,a))+.55*smoothstep(.50,.70,a)*(1.-smoothstep(.72,1.,a)));}
"""

LINE_VERT = """#version 430
in vec3 position,colour;in float when;uniform mat4 vp;uniform float head;out vec3 rgb;out float gone;
void main(){rgb=colour;gone=when-head;gl_Position=vp*vec4(position,1);}
"""
LINE_FRAG = """#version 430
in vec3 rgb;in float gone;uniform float level;layout(location=0) out vec4 frag;
void main(){if(gone>0.)discard;frag=vec4(rgb*level*(1.+5.*exp(gone*.05)),1);}
"""
