self.addEventListener('install', (e) => {
  console.log('[Service Worker] Install');
});

self.addEventListener('fetch', (e) => {
  // Pass through all requests to the network
  e.respondWith(fetch(e.request));
});
