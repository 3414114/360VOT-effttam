from .BaseTracker import BaseTracker
import torch
from easydict import EasyDict as edict
import sot.SiamX.SiamX.lib.models.models as models
from sot.SiamX.tools.utils import *
from sot.SiamX.tools.tracker import get_tracker
class SiamXTracker(BaseTracker):
    """SiamX Tracker 抽象接口实现"""

    def __init__(self,resume=None):
        super(SiamXTracker, self).__init__()
        if(resume is None):
            #error
            raise ValueError("Please provide the path to the pretrained SiamX model.")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = None  # SiamX 网络
        self.sot = None  # base tracker
        self.state = None  # SiamX 内部 SOT 状态
        self.last_pano_mask = None  # torch.uint8, (H,W), 0/1
        # 1. 加载 SiamX

        self.net = models.__dict__["SiamX"](align=False)
        self.net = load_pretrain(self.net, resume)
        self.net.eval()  # 固定
        self.net.cuda()  # 固定cuda

        # 2. 预热 template
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 127, 127).to(self.device)
            self.net.template(dummy)

        # 3. base tracker
        info = edict()
        info.arch = "SiamX"
        info.align = False
        self.sot = get_tracker("base", info)


    def init(self, rgb, target_pos, target_sz):

        self.state = self.sot.init(rgb, target_pos, target_sz, self.net)


    def track(self, rgb):
        self.state = self.sot.track(self.state, rgb)
        # 1. 先用原来的 cxy_wh_2_rect 得到框（浮点）
        # 3. 从 state 中拿出中心点 + wh，转换成左上/右下 (局部坐标系)
        return  self.state['target_pos'], self.state['target_sz']  # cx,cy,w,h