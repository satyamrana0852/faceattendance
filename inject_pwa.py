import os

PWA_TAGS = """
  <link rel="manifest" href="/static/manifest.json">
  <meta name="theme-color" content="#0a0a0f">
  <link rel="apple-touch-icon" href="/static/icon-192.png">
"""

templates_dir = "templates"
for filename in os.listdir(templates_dir):
    if filename.endswith(".html"):
        filepath = os.path.join(templates_dir, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
        
        if "manifest.json" not in content:
            # Inject right after <head>
            content = content.replace("<head>", f"<head>\n{PWA_TAGS}")
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(content)
        print(f"Injected into {filename}")
