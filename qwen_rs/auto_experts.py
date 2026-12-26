"""Optional task dispatch after Qwen prediction. No image identifiers or annotations."""
import re

from .landcover import LABELS


LAND = "sam-flux-centered"
TEMPORAL = "temporal-small"
ALIASES = {"农田":"耕地","水体":"水域","温室":"大棚"}
CLASSES = "|".join(re.escape(x) for x in (*LABELS[1:],*ALIASES))
AREA = r"(?:这张|该|当前)?(?:遥感)?(?:影像|图像|图片|图)(?:上|中|里)?的?"
ACTION = r"(?:勾出|标出|识别出?|找出|圈出|分割出?|提取出?|检测出?|标记出?)"
LAND_REQUEST = re.compile(
    rf"(?:{ACTION})?(?:{AREA})?(?:所有|全部)?(?P<name>{CLASSES})(?:的?(?:分布|范围|掩膜|区域|像素))?"
    rf"|(?:将|把)(?:{AREA})?(?:属于)?(?P<object>{CLASSES})(?:的?(?:范围|像素|区域))?(?:标出来|提取出来|勾出来|圈出来)")
PAIR = r"(?:两期|前后两期|两个时相|双时相|两张)(?:遥感)?(?:影像|图像|图片|图)(?:之间|间|中)?"
CHANGE_REQUEST = re.compile(
    rf"(?:{ACTION}|对比|比较)?(?:{PAIR}的?)?(?:所有|全部)?(?:发生了?)?变化(?:的?(?:位置|区域|范围|掩膜|像素))?"
    rf"|(?:{PAIR})?哪些(?:区域|地方|位置|像素)发生了?变化")


def decide(task,prompt,shapes):
    """Restrict automatic replacement to positive single-class or generic binary queries."""
    if task=="detect":
        return "boxes",None,"qwen_detection"
    shapes = tuple(tuple(s) for s in shapes)
    text = re.sub(r"\s+","",prompt).rstrip("。？?！!")
    text = re.sub(r"^(?:请帮我|帮我|请)","",text)
    if task=="segment" and shapes==((512,512),):
        match = LAND_REQUEST.fullmatch(text)
        if match:
            name = match["name"] or match["object"]
            return LAND,LABELS.index(ALIASES.get(name,name)),"single_land_class"
    elif task=="change" and shapes in (((512,512),)*2,((1024,1024),)*2):
        if CHANGE_REQUEST.fullmatch(text):
            return TEMPORAL,None,"binary_change"
    else:
        return "unsupported",None,"unsupported_grid_or_task"
    return "unsupported",None,"unsupported_instruction"
