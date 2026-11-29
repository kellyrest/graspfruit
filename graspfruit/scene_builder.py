"""Build the MuJoCo scene from pinned official robot and scanned YCB assets."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

TABLE_TOP_Z = 0.07
TABLE_HALF_THICKNESS = 0.035

FRUIT_SPECS = (
    ("apple_0", "apple", 1.10, 0.075),
    ("apple_1", "apple", 0.86, 0.062),
    ("apple_2", "apple", 1.00, 0.070),
    ("banana_0", "banana", 1.00, 0.055),
    ("banana_1", "banana", 0.92, 0.052),
    ("banana_2", "banana", 0.86, 0.050),
    ("pear_0", "pear", 1.00, 0.068),
    ("pear_1", "pear", 0.92, 0.064),
    ("pear_2", "pear", 0.85, 0.060),
)

TEXTURE_SUFFIXES = {"apple": "026", "banana": "024", "pear": "029"}


def _fruit_material(spec, assets: Path, kind: str):
    import mujoco

    suffix = TEXTURE_SUFFIXES[kind]
    texture = spec.add_texture(
        name=f"ycb_{kind}_texture",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        file=str(assets / "ycb" / kind / f"material_0.{suffix}.png"),
    )
    material = spec.add_material(
        name=f"ycb_{kind}_material",
        rgba=[1, 1, 1, 1],
        specular=0.08,
        shininess=0.08,
    )
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture.name
    return material


def _add_bin(
    world,
    name: str,
    center: tuple[float, float, float],
    color,
    half_size: tuple[float, float] = (0.13, 0.11),
):
    import mujoco

    body = world.add_body(name=name, pos=center)
    darker = [max(0.0, value * 0.65) for value in color[:3]] + [1.0]
    half_x, half_y = half_size
    wall_half_height = 0.045
    body.add_geom(
        name=f"{name}_floor",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[half_x, half_y, 0.012],
        rgba=darker,
        friction=[1.2, 0.01, 0.002],
    )
    for index, (pos, size) in enumerate(
        (
            ((half_x, 0, wall_half_height), (0.012, half_y, wall_half_height)),
            ((-half_x, 0, wall_half_height), (0.012, half_y, wall_half_height)),
            ((0, half_y, wall_half_height), (half_x, 0.012, wall_half_height)),
            ((0, -half_y, wall_half_height), (half_x, 0.012, wall_half_height)),
        )
    ):
        body.add_geom(
            name=f"{name}_wall_{index}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=size,
            rgba=color,
            friction=[1.2, 0.01, 0.002],
        )


def build_official_scene(timestep: float, physics_grasp: bool = False):
    """Return a compiled UR5e + Robotiq 2F-85 + YCB fruit model."""
    import mujoco

    assets = Path(__file__).with_name("assets")
    robot_root = assets / "menagerie"
    ur5e = mujoco.MjSpec.from_file(
        str(robot_root / "universal_robots_ur5e" / "ur5e.xml")
    )
    gripper = mujoco.MjSpec.from_file(
        str(robot_root / "robotiq_2f85" / "2f85.xml")
    )
    # Resolve option inheritance explicitly before attaching the child spec.
    # The scene applies its final solver settings immediately afterwards.
    gripper.option.impratio = ur5e.option.impratio
    gripper.option.cone = ur5e.option.cone
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Attach conflict.*")
        ur5e.attach(gripper, site=ur5e.site("attachment_site"), prefix="gripper_")
    ur5e.option.timestep = timestep
    ur5e.option.integrator = mujoco.mjtIntegrator.mjINT_RK4
    ur5e.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    ur5e.option.impratio = 10
    # Mount the base flange on the tabletop.  The official shoulder capsule
    # extends down to 3 mm above that mounting plane; lowering the base into
    # the table by 20 mm otherwise creates a persistent 17 mm penetration.
    ur5e.body("base").pos = np.asarray([-0.30, 0.0, TABLE_TOP_Z])

    world = ur5e.worldbody
    sky = ur5e.add_texture(
        name="bright_sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.72, 0.80, 0.90],
        rgb2=[0.48, 0.57, 0.68],
        width=512,
        height=3072,
    )
    del sky  # The skybox role is established by its texture type.
    world.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[3, 3, 0.1],
        rgba=[0.62, 0.67, 0.73, 1],
    )
    world.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.38, 0, TABLE_TOP_Z - TABLE_HALF_THICKNESS],
        size=[0.68, 0.66, TABLE_HALF_THICKNESS],
        rgba=[0.72, 0.76, 0.80, 1],
        friction=[1.3, 0.01, 0.002],
    )
    world.add_light(
        name="key_light",
        pos=[0.2, -0.7, 2.0],
        dir=[0.1, 0.2, -1],
        diffuse=[0.78, 0.78, 0.78],
        ambient=[0.18, 0.18, 0.18],
        specular=[0.12, 0.12, 0.12],
        castshadow=False,
    )
    world.add_light(
        name="fill_light",
        pos=[1.2, 0.8, 1.4],
        dir=[-0.5, -0.3, -1],
        diffuse=[0.38, 0.42, 0.48],
        ambient=[0.10, 0.10, 0.12],
        castshadow=False,
    )
    # Feature 1 prioritises reliable instance separation and bin verification.
    # A true overhead camera removes perspective shortening and keeps the
    # complete tabletop visible; the identity camera orientation looks along
    # MuJoCo local -Z, straight down at the table.
    world.add_camera(
        name="overview",
        pos=[0.38, 0.0, 1.82],
        quat=[1.0, 0.0, 0.0, 0.0],
        fovy=50,
    )
    presentation_position = np.asarray([1.35, -1.25, 1.42])
    presentation_target = np.asarray([0.27, 0.0, 0.22])
    presentation = world.add_camera(
        name="presentation",
        pos=presentation_position,
        fovy=48,
    )
    presentation.alt.type = mujoco.mjtOrientation.mjORIENTATION_ZAXIS
    presentation.alt.zaxis = presentation_position - presentation_target

    _add_bin(world, "blue_bin", (0.27, -0.50, 0.082), [0.06, 0.28, 0.90, 1])
    _add_bin(
        world,
        "green_bin",
        (0.27, 0.50, 0.082),
        [0.08, 0.72, 0.14, 1],
        half_size=(0.17, 0.14),
    )
    materials = {
        kind: _fruit_material(ur5e, assets, kind) for kind in ("apple", "banana", "pear")
    }
    for body_name, kind, scale, spawn_z in FRUIT_SPECS:
        visual_mesh = ur5e.add_mesh(
            name=f"{body_name}_visual_mesh",
            file=str(assets / "ycb" / kind / "visual.obj"),
            scale=[scale, scale, scale],
        )
        collision_mesh = ur5e.add_mesh(
            name=f"{body_name}_collision_mesh",
            file=str(assets / "ycb" / kind / "collision.obj"),
            scale=[scale, scale, scale],
        )
        body = world.add_body(name=body_name, pos=[0.50, 0, spawn_z])
        body.add_freejoint(name=f"{body_name}_free")
        body.add_geom(
            name=f"{body_name}_visual",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=visual_mesh.name,
            material=materials[kind].name,
            contype=0,
            conaffinity=0,
            group=2,
        )
        nominal_mass = {"apple": 0.068, "banana": 0.066, "pear": 0.075}[kind]
        body.add_geom(
            name=f"{body_name}_collision",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=collision_mesh.name,
            mass=nominal_mass * scale**3,
            friction=[1.4, 0.01, 0.003],
            group=3,
            rgba=[0, 0, 0, 0],
        )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Attach conflict.*")
        model = ur5e.compile()
    # The stock UR gains are tuned for the bare wrist.  The attached 2F-85
    # adds enough mass and lever arm that the wrist otherwise settles about
    # 2--3 cm away from its command.  Preserve the official controller form
    # while scaling its stiffness/damping for the payload.
    model.actuator_gainprm[:6, 0] *= 4.0
    model.actuator_biasprm[:6, 1] *= 4.0
    model.actuator_biasprm[:6, 2] *= 2.0
    if physics_grasp:
        # The stock Menagerie 2F-85 silicone pads set priority=1 with low
        # sliding friction (0.6-0.7) and condim=3 (no torsional friction),
        # overriding the fruit's friction parameters and limiting the tendon
        # force to +/-5 N. For pure-physics grasping (no kinematic attach),
        # enable torsional friction (condim=4), realistic high-friction
        # silicone pads, compliant contact impedance, and stronger finger force.
        for pad_name in (
            "gripper_right_pad1",
            "gripper_right_pad2",
            "gripper_left_pad1",
            "gripper_left_pad2",
        ):
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, pad_name)
            if gid >= 0:
                model.geom_condim[gid] = 4
                model.geom_friction[gid] = np.asarray([1.8, 0.04, 0.006])
                model.geom_solref[gid] = np.asarray([0.005, 1.0])
                model.geom_solimp[gid] = np.asarray([0.95, 0.995, 0.001, 0.5, 2.0])
        for body_name, _, _, _ in FRUIT_SPECS:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{body_name}_collision")
            if gid >= 0:
                model.geom_condim[gid] = 4
        finger_act = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper_fingers_actuator"
        )
        if finger_act >= 0:
            model.actuator_forcerange[finger_act] = np.asarray([-16.0, 16.0])
            model.actuator_biasprm[finger_act, 2] = -15.0
    return model
