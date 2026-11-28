"""Run with: blender -b --factory-startup --python-exit-code 1 --python tests/roundtrip_mesh_modes.py."""

from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

import bpy

repo = Path(sys.argv[-1]) if '--' in sys.argv else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo))
from k2_export import ExportOptions, export_k2_mesh
from k2_import import create_blender_mesh


def sample_mesh():
    mesh = bpy.data.meshes.new('Triangle')
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    obj = bpy.data.objects.new(mesh.name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.select_set(True)
    return obj


def sample_rig():
    rig = bpy.data.objects.new('Rig', bpy.data.armatures.new('Rig'))
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    for name in ('near', 'far'):
        bone = rig.data.edit_bones.new(name)
        bone.tail.y = 1
    bpy.ops.object.mode_set(mode='OBJECT')
    return rig


def roundtrip(folder, name, expected, mode, include_empty_bone_chunk=False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rig = sample_rig() if expected else None
    obj = sample_mesh()
    if rig is not None:
        # The first group is a valid bone but does not necessarily have any weights.
        obj.vertex_groups.new(name='near')
        obj.vertex_groups.new(name='far')
        for i, weights in enumerate(expected):
            for bone, weight in weights.items():
                obj.vertex_groups[bone].add([i], weight, 'REPLACE')

    file = folder / f'{name}.model'
    export_k2_mesh(str(file), ExportOptions(apply_modifiers=False, force_static=rig is None,
                                            copy_textures=False, export_materials=False,
                                            export_model_def=False))
    raw = file.read_bytes()
    cursor = 4
    while cursor < len(raw):
        tag, length = struct.unpack_from('<4sI', raw, cursor)
        if tag == b'mesh':
            break
        cursor += 8 + length
    else:
        raise AssertionError('Exported file has no mesh chunk')
    if include_empty_bone_chunk:
        file.write_bytes(raw[:cursor]+struct.pack('<4sI', b'bone', 0)+raw[cursor:])

    imported, imported_rig = create_blender_mesh(str(file), name, flipuv=True)
    assert imported is not None and len(imported.data.polygons) == 1, name
    actual_mode, = struct.unpack_from('<i', raw, cursor+12)
    assert actual_mode == mode, (name, actual_mode)
    assert (imported_rig is None) == (rig is None), name
    actual = [{imported.vertex_groups[g.group].name: g.weight for g in v.groups}
              for v in imported.data.vertices]
    assert actual == (expected or [{}, {}, {}]), (name, actual)


with TemporaryDirectory() as temp:
    folder = Path(temp)
    roundtrip(folder, 'rigid', [{'far': 1.0}]*3, 2)
    roundtrip(folder, 'split', [{'near': 1.0}, {'far': 1.0}, {'far': 1.0}], 1)
    roundtrip(folder, 'blend', [{'near': .25, 'far': .75}, {'far': 1.0}, {'near': 1.0}], 1)
    roundtrip(folder, 'static', None, 2)
    roundtrip(folder, 'static_with_bone_chunk', None, 2, include_empty_bone_chunk=True)
print('K2 mesh round trips passed')
