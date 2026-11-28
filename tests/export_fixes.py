"""Run with: blender -b --factory-startup --python-exit-code 1 --python tests/export_fixes.py.

Covers: real material names without companion files, multi-material split, bind-pose mesh
export, armature object transform in bone matrices, and the same transform in clips.
"""

from math import radians
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

import bpy
from mathutils import Vector

repo = Path(sys.argv[-1]) if '--' in sys.argv else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo))
from k2_export import ExportOptions, export_k2_clip, export_k2_mesh

OPTIONS = dict(copy_textures=False, export_materials=False, export_model_def=False)


def chunks(raw, magic):
    assert raw[:4] == magic
    cursor = 4
    while cursor < len(raw):
        tag, length = struct.unpack_from('<4sI', raw, cursor)
        yield tag, raw[cursor+8:cursor+8+length]
        cursor += 8 + length


def mesh_chunks(raw):
    """[(name, material)] per mesh chunk."""
    out = []
    for tag, data in chunks(raw, b'SMDL'):
        if tag == b'mesh':
            name_len, material_len = data[40:42]
            out.append((data[42:42+name_len].decode(), data[43+name_len:43+name_len+material_len].decode()))
    return out


def vertices(raw):
    return [struct.unpack_from('<3f', data, 4+12*i)
            for tag, data in chunks(raw, b'SMDL') if tag == b'vrts'
            for i in range((len(data)-4)//12)]


def bone_translations(raw):
    data, = [d for t, d in chunks(raw, b'SMDL') if t == b'bone']
    cursor, out = 0, {}
    while cursor < len(data):
        rows = struct.unpack_from('<12f', data, cursor+52)  # base matrix, transposed 4x3
        name_len = data[cursor+100]
        out[data[cursor+101:cursor+101+name_len].decode()] = Vector(rows[9:12])
        cursor += 102 + name_len
    return out


def clip_translation(raw, bone):
    values = {}
    for tag, data in chunks(raw, b'CLIP'):
        if tag == b'bmtn':
            _, kind, keys, name_len = struct.unpack_from('<3IB', data)
            if data[13:13+name_len].decode() == bone and kind in (0, 1, 2, 7, 8, 9):
                values[kind] = struct.unpack_from('<f', data, 14+name_len)[0]
    return Vector((values[0], values[1], values[2])), Vector((values[7], values[8], values[9]))


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def triangle(name='Triangle', faces=((0, 1, 2),), verts=((0, 0, 0), (1, 0, 0), (0, 1, 0))):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(list(verts), [], list(faces))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.select_set(True)
    return obj


def rig(location=(0, 0, 0), rotation_z=0.0, scale=1.0):
    obj = bpy.data.objects.new('Rig', bpy.data.armatures.new('Rig'))
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    root = obj.data.edit_bones.new('root')
    root.tail.y = 1
    child = obj.data.edit_bones.new('child')
    child.head.y, child.tail.y = 1, 2
    child.parent = root
    bpy.ops.object.mode_set(mode='OBJECT')
    obj.location = location
    obj.rotation_euler.z = rotation_z
    obj.scale = (scale,)*3
    bpy.context.view_layer.update()
    return obj


def close(a, b):
    return (Vector(a) - Vector(b)).length < 1e-4


def material_names(folder):
    reset()
    obj = triangle()
    obj.data.materials.append(bpy.data.materials.new('skin'))
    file = folder/'material.model'
    export_k2_mesh(str(file), ExportOptions(force_static=True, **OPTIONS))
    assert mesh_chunks(file.read_bytes()) == [('Triangle', 'skin')], mesh_chunks(file.read_bytes())


def split_materials(folder):
    reset()
    obj = triangle('Quad', faces=((0, 1, 2), (1, 3, 2)), verts=((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)))
    for name in ('cloth', 'metal'):
        obj.data.materials.append(bpy.data.materials.new(name))
    obj.data.polygons[1].material_index = 1
    file = folder/'split.model'
    export_k2_mesh(str(file), ExportOptions(force_static=True, **OPTIONS))
    raw = file.read_bytes()
    assert mesh_chunks(raw) == [('Quad.cloth', 'cloth'), ('Quad.metal', 'metal')], mesh_chunks(raw)
    head, = [d for t, d in chunks(raw, b'SMDL') if t == b'head']
    assert struct.unpack_from('<2i', head) == (3, 2)


def bind_pose(folder):
    reset()
    arm = rig()
    obj = triangle()
    obj.vertex_groups.new(name='root').add([0, 1, 2], 1.0, 'REPLACE')
    obj.modifiers.new('Armature', 'ARMATURE').object = arm
    obj.parent = arm
    arm.pose.bones['root'].rotation_mode = 'XYZ'
    arm.pose.bones['root'].rotation_euler.z = radians(90)
    bpy.context.view_layer.update()
    file = folder/'bind.model'
    export_k2_mesh(str(file), ExportOptions(apply_modifiers=True, **OPTIONS))
    got = vertices(file.read_bytes())
    assert all(close(a, b) for a, b in zip(got, [(0, 0, 0), (1, 0, 0), (0, 1, 0)])), got
    assert arm.data.pose_position == 'POSE'


def object_transform(folder):
    reset()
    arm = rig(location=(1, 2, 3), rotation_z=radians(90), scale=2.0)
    triangle()
    file = folder/'transform.model'
    export_k2_mesh(str(file), ExportOptions(apply_modifiers=True, **OPTIONS))
    bones = bone_translations(file.read_bytes())
    for name in ('root', 'child'):
        expected = arm.matrix_world @ arm.data.bones[name].head_local
        assert close(bones[name], expected), (name, bones[name], expected)

    file = folder/'transform.clip'
    for obj in bpy.context.view_layer.objects:
        obj.select_set(obj == arm)
    export_k2_clip(str(file), ExportOptions(apply_modifiers=True), frame_start=0, frame_end=0)
    raw = file.read_bytes()
    root, root_scale = clip_translation(raw, 'root')
    child, child_scale = clip_translation(raw, 'child')
    assert close(root, (1, 2, 3)), root
    assert close(child, (0, 2, 0)), child  # one unit along the parent bone, times the object scale
    assert close(root_scale, (1, 1, 1)) and close(child_scale, (1, 1, 1)), (root_scale, child_scale)


with TemporaryDirectory() as temp:
    folder = Path(temp)
    material_names(folder)
    split_materials(folder)
    bind_pose(folder)
    object_transform(folder)
print('K2 export fixes passed')
