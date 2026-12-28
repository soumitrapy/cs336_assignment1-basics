import modal

app = modal.App("volume-shell")

volume = modal.Volume.from_name(
    "cs336",
    create_if_missing=True,
    version=2,
)

image = modal.Image.debian_slim().apt_install(
    "wget",
    "curl",
    "git",
)

@app.function(
    image=image,
    volumes={"/cs336": volume},
    timeout=3600,
)
def shell():
    pass