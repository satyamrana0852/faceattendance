const CACHE_NAME = 'face-attend-v1';
const ASSETS = [
  './',
  'index.html',
  'register.html',
  'recognize.html',
  'attendance.html',
  'samples.html',
  'js/db.js',
  'js/face-api.min.js',
  'models/ssd_mobilenetv1_model-weights_manifest.json',
  'models/ssd_mobilenetv1_model-shard1',
  'models/face_landmark_68_model-weights_manifest.json',
  'models/face_landmark_68_model-shard1',
  'models/face_recognition_model-weights_manifest.json',
  'models/face_recognition_model-shard1',
  'static/icon-192.png',
  'static/manifest.json'
];

self.addEventListener('install', (e) => {
  e.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(ASSETS))
  );
});

self.addEventListener('fetch', (e) => {
  e.respondWith(
    caches.match(e.request).then((res) => res || fetch(e.request))
  );
});
