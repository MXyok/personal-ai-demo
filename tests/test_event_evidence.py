"""核对页面导航、编辑区与已发气泡，防止将外层页面内容归给机主。"""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw
from tools.event_evidence import confirm_sent, screen_evidence
from tools.event_model import choose_action


class EvidenceTests(unittest.TestCase):
    def test_assistant_composer_excludes_candidates_and_placeholder(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            raw="你好，我能帮什么忙吗？\n煤气灶火\n深度思考\n智能搜索\nnian'nian\n年年\n念念"
            md=p/"frame.md"
            md.write_text("## Complete OCR Text\n\n"+raw+"\n\n## Text Blocks\n",encoding="utf-8")
            cue=screen_evidence(md,p/"unused.jpg")
            self.assertEqual(cue["view"],"conversation")
            self.assertEqual(cue["draft"],"煤气灶火")
            md2=p/"empty.md"
            md2.write_text("## Complete OCR Text\n\n你好，我能帮什么忙吗？\n发消息或按住说话\n深度思考\n智能搜索\n\n## Text Blocks\n",encoding="utf-8")
            self.assertEqual(screen_evidence(md2,p/"unused.jpg")["draft"],"")

    def test_existing_right_bubble_is_not_a_new_send(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            frames=[]
            for i,sent in enumerate([False,True,True]):
                image=p/f"{i}.jpg";ocr=p/f"{i}.md"
                im=Image.new("RGB",(200,400),(235,235,235))
                if sent:
                    ImageDraw.Draw(im).rectangle((85,145,185,175),fill=(149,236,105))
                im.save(image)
                line="0001 | [x=90,y=150,75×20] | score=0.999 测试回复"
                ocr.write_text("## Complete OCR Text\n\n测试回复\n\n## Text Blocks\n\n"+line,encoding="utf-8")
                frames.append(SimpleNamespace(image=image,ocr=ocr))
            self.assertEqual(confirm_sent(frames[0],frames[1]),"测试回复")
            self.assertEqual(confirm_sent(frames[1],frames[2]),"")

    def test_pending_navigation_and_related_content(self):
        def obs(a,b,relation="same_task",app="no"):
            return dict(previous_view=a,current_view=b,relation=relation,app_change=app)
        self.assertEqual(choose_action(obs("conversation","conversation_list"),None),"defer")
        self.assertEqual(choose_action(obs("conversation_list","conversation_list"),4),"defer")
        self.assertEqual(choose_action(obs("conversation_list","conversation","different_task"),4),"new")
        self.assertEqual(choose_action(obs("market_entry","market_view","different_task"),None),"same")
        self.assertEqual(choose_action(obs("conversation","attachment","different_task"),None),"same")
        self.assertEqual(choose_action(obs("target","conversation_list","different_task","yes"),None),"new")
        self.assertEqual(choose_action(obs("conversation_list","list_operation"),4),"new")


if __name__=="__main__":
    unittest.main()


class ReturnAssociationTests(unittest.TestCase):
    def test_current_event_match_means_no_historical_return(self):
        from tools.event_model import EventModel
        model=EventModel.__new__(EventModel)
        def followup(frames,context,schema,result,key,verify):
            answer={"matches_id":"e4","basis":"当前联系人对应当前事件。"}
            verify(answer)
            result[key]=answer
            return answer
        model.followup=followup
        result={"action":"same","continues_from":"","basis":"进入当前会话。"}
        current=SimpleNamespace(description="当前私聊")
        model.check_return(current,current,result,{"id":"e4"},[{"id":"e1"}],10)
        self.assertEqual(result["action"],"same")
        self.assertEqual(result["return_check"]["matches_id"],"")
        self.assertEqual(result["continues_from"],"")
