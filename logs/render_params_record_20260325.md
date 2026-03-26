# Render Parameter Record (2026-03-25)

## Single-view shot (approved brightness)
- Script: `scripts/blender_render_single_ortho_view.py`
- Input mesh (GLB): `/home/hyp/contrast/testset/figure/_single_input_7/7_shaded.glb`
- Output image: `/home/hyp/contrast/testset/figure/rendered_views_single/7__right45_up30_zoomout.webp`

### Camera / framing
- Projection: ORTHO
- Elevation: `30`
- Azimuth: `-45` (right 45°)
- Radius: `1.5`
- Ortho scale: `1.3`
- Normalize scale: `0.8`

### Brightness
- Exposure: `1.8`
- Environment strength: `2.2`

### Render basics
- Engine: `BLENDER_EEVEE`
- Width/Height: `1024 x 1024`
- Film transparent: `True`
- Env map: `/home/hyp/bpy-renderer/assets/env_textures/brown_photostudio_02_1k.exr`

### Reproduce command
```bash
blender --background --python scripts/blender_render_single_ortho_view.py -- \
  --input_glb /home/hyp/contrast/testset/figure/_single_input_7/7_shaded.glb \
  --output_file /home/hyp/contrast/testset/figure/rendered_views_single/7__right45_up30_zoomout.webp \
  --elevation 30 --azimuth -45 --radius 1.5 \
  --ortho_scale 1.3 --normalize_scale 0.8 \
  --exposure 1.8 --env_strength 2.2
```

## Six-view orthographic shot (approved brightness)
- Script: `scripts/blender_render_six_ortho_views_bright.py`
- Input mesh: `/home/hyp/contrast/mesh/6.obj`
- Output dir: `/home/hyp/contrast/testset/figure/rendered_views_six_bright_6_obj`

### Camera / framing
- Projection: ORTHO
- Views: `front`, `right`, `back`, `left`, `top`, `bottom`
- Radius: `1.5`
- Ortho scale: `1.3`
- Normalize scale: `0.8`

### Brightness (current approved)
- Exposure: `-0.8`
- Environment strength: `0.6`

### Render basics
- Engine: `BLENDER_EEVEE`
- Width/Height: `1024 x 1024`
- Film transparent: `True`
- Env map: `/home/hyp/bpy-renderer/assets/env_textures/brown_photostudio_02_1k.exr`

### Reproduce command
```bash
blender --background --python scripts/blender_render_six_ortho_views_bright.py -- \
  --input_glb /home/hyp/contrast/mesh/6.obj \
  --output_dir /home/hyp/contrast/testset/figure/rendered_views_six_bright_6_obj \
  --radius 1.5 --ortho_scale 1.3 --normalize_scale 0.8 \
  --exposure -0.8 --env_strength 0.6
```
