"""Frozen V1 configuration conventions shared by the original tasks and variants."""


def validate_variant(task):
    if "variant_id" in task:
        l1 = task["id"] in {"L1-01", "L1-02", "L1-03", "L1-04", "L1-05"}
        l2 = task["id"] in {"L2-01", "L2-02", "L2-03", "L2-04", "L2-05", "L2-06"}
        versioned_scene = task["id"] in {"L2-07", "L3-01", "L3-02", "L3-03", "L3-04"}
        if (task["variant_id"] != task["id"] + "_v3"
                or task.get("scene_delivery") != "video_20261015"
                or not ((l1 and task.get("initial_placement_profile") == "l1_xy_random_p03_20261018")
                        or (l2 and task.get("initial_layout") == "l2_p01")
                        or (versioned_scene and task.get("scene_variant") == task["variant_id"]))):
            raise ValueError("variant_id requires a matching initial layout or versioned scene")
    if "scene_variant" in task:
        from ...video_delivery import scenes
        if (task["scene_variant"] != task.get("variant_id")
                or task["scene_variant"] not in scenes()):
            raise ValueError("scene_variant must select the registered variant scene")


V1_EMPTY_HANDS = "Both hands start empty. Props are physically supported in the declared initial layout. No task object is pre-attached to a gripper."


def grasp_mode(task_id):
    constrained = {
        "L2-01",
        "L2-02",
        "L2-03",
        "L2-04",
        "L2-05",
        "L2-06",
        "L2-07",
        "L3-01",
        "L3-03",
        "L3-04",
    }
    return "contact_inspection" if task_id in constrained else "lift"
