// Caches the app shell so the mobile app opens without a connection; API calls always go to the network.
const C='lagoschain-market-v2.1';const SHELL=['/app','/manifest.webmanifest','/static/icon.svg','/api/v1/catalogue'];
self.addEventListener('install',e=>e.waitUntil(caches.open(C).then(c=>c.addAll(SHELL))));
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(ks=>Promise.all(ks.filter(k=>k!==C).map(k=>caches.delete(k))))));
self.addEventListener('fetch',e=>{const u=new URL(e.request.url);if(e.request.method!=='GET')return;
 if(SHELL.includes(u.pathname)){e.respondWith(fetch(e.request).then(r=>{const cp=r.clone();caches.open(C).then(c=>c.put(e.request,cp));return r}).catch(()=>caches.match(e.request)))}});
