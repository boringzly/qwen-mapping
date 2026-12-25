"""Static-image inference from the official SAM 3.1 multiplex detector, no video propagation."""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import torch

from scripts.night import checksum, require
from scripts.sam_refine import iou, refine, MODES

SOURCE = "8a0d491a3db545df8ef4a72893a01dbb5de8a33d"
CHECKPOINT = Path("/models/sam3.1/sam3.1_multiplex.pt")
WEIGHT = "0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6"
VARIANTS = (*MODES,"concept","fused")
# Translate words in the user instruction only. No validation class ID is supplied.
TERMS = {"耕地":"cropland","林地":"forest","水域":"water","草地":"grassland",
         "居民地":"residential area","道路":"road","大棚":"greenhouse",
         "园地":"orchard","裸地":"bare ground","硬化地表":"paved surface"}


def concept(prompt,dates):
    if dates==2:
        return "building"
    words = [en for zh,en in TERMS.items() if zh in prompt]
    require(len(words)==1,"Unknown semantic prompt in pilot")
    return words[0]


def normalized_box(box,w,h):
    x,y,u,v=box
    return [(x+u)/(2*w),(y+v)/(2*h),(u-x)/w,(v-y)/h]


def novel_buildings(a,b):
    """Bidirectional semantic difference, allowing two pixels of position tolerance."""
    delta = (b & ~ndi.maximum_filter(a,size=5)) | (a & ~ndi.maximum_filter(b,size=5))
    ids,_ = ndi.label(delta,structure=np.ones((3,3)))
    return (ids!=0) & (np.bincount(ids.ravel())[ids]>=16)


def combine(z,edge,concept_mask,change):
    if change:
        # Building evidence can add a weak candidate. A non-building change is never vetoed.
        return edge | (concept_mask & (z>=-1.5))
    if not concept_mask.any():
        return edge.copy()
    # Text evidence only changes uncertain areas of the Qwen + box-prompt prediction.
    return np.where(np.abs(z)<.75,concept_mask,edge)


def build():
    import sam3.model_builder as b
    from sam3.model.sam3_multiplex_detector import Sam3MultiplexDetector
    from sam3.model.vl_combiner import SAM3VLBackboneTri
    bpe="/opt/sam31/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
    tri = b._create_multiplex_tri_backbone(compile_mode=None,use_fa3=False,use_rope_real=False)
    backbone = SAM3VLBackboneTri(visual=tri,text=b._create_text_encoder(bpe),scalp=0)
    return Sam3MultiplexDetector(num_feature_levels=1,backbone=backbone,
        transformer=b._create_sam3_transformer(use_fa3=False),
        segmentation_head=b._create_segmentation_head(use_fa3=False),
        semantic_segmentation_head=None,input_geometry_encoder=b._create_geometry_encoder(),
        use_early_fusion=True,use_dot_prod_scoring=True,dot_prod_scoring=b._create_dot_product_scoring(),
        supervise_joint_box_scores=True,is_multiplex=True).eval()


class Sam31:
    def __init__(self):
        from sam3.model.sam3_image_processor import Sam3Processor
        require(CHECKPOINT.stat().st_size==3502755717 and checksum(CHECKPOINT)==WEIGHT,
                "Unexpected SAM 3.1 release")
        state=torch.load(CHECKPOINT,map_location="cpu",weights_only=True,mmap=True)
        state=state.get("model",state)
        detector={k.removeprefix("detector."):v for k,v in state.items() if k.startswith("detector.")}
        net=build()
        require(len(detector)==1166 and sum(p.numel() for p in net.parameters())==853556534,
                "Detector architecture drift")
        net.load_state_dict(detector,strict=True)
        net.requires_grad_(False)
        self.proc=Sam3Processor(net,device="cpu",confidence_threshold=.5)

    def _read(self,ctx,shape):
        masks=ctx["masks"][:,0].numpy()
        scores=ctx["scores"].float().numpy()
        require(len(masks)==len(scores) and masks.shape[1:]==shape and masks.dtype==bool and
                np.isfinite(scores).all(),"Invalid SAM 3.1 output")
        return masks,scores

    @torch.inference_mode()
    def infer(self,z,images,prompt):
        phrase=concept(prompt,len(images))
        concepts=[]
        def process(rgb,items):
            h,w=rgb.shape[:2]
            ctx=self.proc.set_image(Image.fromarray(rgb))
            state=self.proc.set_text_prompt(prompt=phrase,state=ctx)
            masks,_=self._read(state,(h,w))
            concepts.append(masks.any(axis=0))
            selected,quality=[],[]
            for region,box,_,_ in items:
                self.proc.reset_all_prompts(ctx)
                state=self.proc.add_geometric_prompt(box=normalized_box(box,w,h),label=True,state=ctx)
                masks,scores=self._read(state,(h,w))
                if len(scores):
                    idx=max(range(len(scores)),key=lambda k:iou(masks[k],region)*float(scores[k]))
                    selected.append(masks[idx].copy())
                    quality.append(float(scores[idx]))
                else:
                    selected.append(np.zeros_like(region))
                    quality.append(0.)
            return selected,quality
        with torch.autocast("cpu",dtype=torch.bfloat16):
            result,stats=refine(z,images,process)
            if not concepts:
                for rgb in images:
                    process(rgb,[])
        require(len(concepts)==len(images),"Date mismatch")
        raw=concepts[0] if len(images)==1 else novel_buildings(*concepts)
        result["concept"]=raw
        result["fused"]=combine(z,result["edge"],raw,len(images)==2)
        stats["concept_nonempty"]=int(raw.any())
        return result,stats
