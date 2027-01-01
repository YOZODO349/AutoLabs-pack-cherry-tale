"""樱境物语的每日任务：每一步怎么点。

只适用于樱境物语；欲神幻想的规则（精力药水、复刻、活动至少 10 次等）不在这里，别套用。

坐标系一律设备像素 2560x1600。规则先写在 recon/游戏知识-樱境物语.md，这里照着实现。
禁区：充值、召唤付费项、商店购买、市集、「今日不再显示」、买钻石/礼包。
"""
from __future__ import annotations

import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import cv2
import numpy as np

from gamepilot import balances, deadlines
from gamepilot.engine import Engine, HomeLost, StepFailed, GameMaintenance

PACKAGE = "com.neversoft.rpg.erolabs"
BOOT = "boot"
# 这一轮有段没做完时，这几段做完了也要留进「续接」再做一次（2026-12-06：冒险 / 公会 23:00 续接时才做完，
# 公会栏「参加试炼的航道」等任务那时才达成，任务段 22:50 已经跑过，没人再去领）
REDO_AFTER_LEFTOVERS = ("tasks",)

# 主页与通用按钮
HOME_HOUSE = (2509, 130)          # 各内页右上角小房子
BLANK = (250, 200)                # 主页点空白：把被隐藏的 UI 唤回来
SCREEN_CENTER = (1280, 800)       # 主页正中是角色，点它唤醒观赏模式最安全（用户 2026-11-26）
TITLE_ENTER = (1264, 1408)        # 标题页「进入游戏」
LOGIN_TAP_ANY = (1280, 400)       # 「请点击任一处」
BANNER_X = (2204, 356)            # 活动 banner 右上 X
BANNER_TEXTS = ("限定英雄登场",)
BANNER_DONT_SHOW_ROI = (250, 1230, 700, 160)   # banner 左下「今日不再显示」勾选框（禁区，只拿来认 banner）
BANNER_SPOTS = [(700, 630, 420, 140), BANNER_DONT_SHOW_ROI]      # banner 标题「限定英雄登场！」+ 左下勾选框
DAILY_ATTEND_X = (2468, 318)      # 每日出席活动页 X
WEEK_X = (2350, 250)              # 7 天登录奖励页（无 X，点空白关）
NET_OK = (1264, 1089)             # 断线弹窗「确认」
RELOGIN_CANCEL = (1120, 1062)     # 标题页「是否重新登入？」的「取消」（确认＝切账号，别点）

# 主页右上角
HOME_GIFTS = (2170, 285)          # 特惠礼包图标正中（2186,302 偏下，点了没反应，2026-11-26）
HOME_WELFARE = (2318, 302)        # 福利
HOME_SUMMON = (2472, 302)         # 召唤
HOME_FRIENDS = (2367, 137)        # 好友（两个小人中间爱心）
HOME_MAIL = (2487, 137)           # 信箱（信封）
PROFILE_X = (2495, 147)           # 好友资料页（玩家资讯 / 队伍情报）右上 X
PROFILE_TABS_ROI = (300, 300, 1400, 160)
ACCOUNT_ROI = (0, 190, 440, 130)  # 自己的「帐号」页左栏第一格「帐号资讯」（主页左上名牌点进来的那页，右上是小房子）
MAIL_TITLE_ROI = (1080, 180, 400, 110)    # 信箱窗顶上正中的「信箱」
MAIL_X = (2382, 205)                      # 信箱窗右上 X

# 只认这几小块，不认整屏（2026-12-06：手机上认一次整屏 6.5 秒、烧 24 秒 CPU，回主页 / 登录弹窗每一圈都认，手机发烫）。
# 位置是在 800 多张历史截图上量的（runs/ocr_roi/），每块四周留了约 40 像素。
HINT_ROI = (960, 1370, 520, 160)          # 底部中间：「请点击任一处」「点选任一处继续」「进入游戏」「获得积分」
MAINT_ROI = (800, 700, 960, 140)          # 「系统资讯」弹窗正文：维护时「系统维护中」，断线时「目前网路不稳断线了…」（同一个窗、同一个「确认」）
DIALOG_ROI = (600, 590, 1360, 130)        # 系统讯息弹窗正文第一行：「是否关闭游戏？」「是否要进行签到」「是否重新登入」
ATTEND_TITLE_ROI = (1600, 330, 380, 110)  # 「每日出席活动」标题
WEEK_TITLE_ROI = (280, 200, 620, 130)     # 7 天页标题「丰饶祭典登入奖励」
GIFTS_TITLE_ROI = (0, 30, 520, 160)       # 商城页左上「特惠礼包」

def pink_loader(frame) -> bool:
    """网络卡住时屏幕中间的粉色「月亮仙子」加载动画（用户 2026-11-26：它在时点击无效，等它消失）。
    实测动画是一整块约 9600 像素、高约 215 宽约 120 的竖长品红色；奖励窗「Congratulations」里的
    紫色爱心球有 5600 像素但接近正方形（2026-11-27 被它卡住过），其他画面最大的品红块不到 2300。"""
    roi = frame[300:1300, 700:1900].astype(int)
    b, g, r = roi[..., 0], roi[..., 1], roi[..., 2]
    mask = ((r > 200) & (b > 150) & (g < 140) & (r - g > 90)).astype("uint8")
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    # 1280x800 的画面放大后，这块会从细处断成上下两截（约 5800 + 3800），所以把够大的几块合起来量
    big = [[int(v) for v in s] for s in stats[1:] if s[4] > 2500]
    if not big:
        return False
    w = max(x + bw for x, _, bw, _, _ in big) - min(s[0] for s in big)
    h = max(y + bh for _, y, _, bh, _ in big) - min(s[1] for s in big)
    return sum(s[4] for s in big) > 7500 and h > 1.4 * w


BUSY = pink_loader                  # 引擎把它当成转圈：只等不点，读字前也先等它消失

# 樱境 2026-12-13 防误触充值 / 花钻（引擎 Engine.guard_tap，每次点击前都过一遍；规则只适用于樱境）：
#   禁区＝主页和各内页顶栏钻石 / 金币 / 体力右边的「+」、竞技场和荣耀之巅「今日可挑战次数」右边的黄色「+」（都只通向购买窗）；
#   落点复核＝落点那一条按钮上认出「购买 / 储值 / 充值」或「<钻石数> 开动」就不点；同一条上写着「免费」的不算
#   （英雄召唤的免费那一下，按钮上就是「免费 | 购买1个」）；点「确认 / 确定」前再认一遍弹窗正文里有没有钻石、储值。
#   面板里选了要花钻的步骤（买体力、买挑战次数、宴席邀好友）用 e.allow_spend 放行。量法和样图见 tests/test_spend_guard_offline.py
SPEND_GUARD = {
    "zones": [(1067, 75, 100, 90), (1405, 75, 100, 90), (1745, 75, 100, 90),
              (1664, 1394, 100, 100, (1100, 1390, 420, 110), "可挑战次数"),      # 竞技场列表
              (687, 962, 100, 100, (120, 955, 420, 110), "可挑战次数")],         # 荣耀之巅
    "words": r"购买|購買|储值|儲值|充值|\d+开动",
    "free": r"免费|免費",
    "confirm": r"确认|確認|确定|確定",
    "body_roi": (560, 380, 1440, 620),
    "body_words": r"钻石|鑽石|储值|儲值|充值|ECoin|购买|購買",
}

INTERRUPTS = [
    ("net_confirm", "断线弹窗（点确认重新连线）"),
]


# --------------------------------------------------------------------------- helpers
def check_maintenance(e: Engine, frame=None) -> None:
    """2026-12-09 07:00 停服更新：标题页点「进入游戏」后弹「系统资讯 / 系统维护中 / 确认」，和断线弹窗同一个样子。
    旧代码当断线点确认，后面是维护公告，等 150 秒、强制重启再等，一直到失败。认出来就停这一轮、告诉用户。"""
    text = e.ocr_spots([MAINT_ROI], frame)
    if "维护" in text or "維護" in text:
        raise e.game_maintenance("弹窗「系统维护中」")


def net_ok(e: Engine) -> None:
    """断线弹窗点确认。点之前先看是不是维护弹窗。"""
    check_maintenance(e)
    e.tap(*NET_OK, "断线确认")


def clear_popup(e: Engine, frame) -> tuple[int, int] | None:
    """全局弹窗：断线窗「目前网路不稳断线了，请按「确认」重新连线。」任何时候都会弹（用户 2026-12-11：设成全局识别，卡住时先看是不是断线）。
    引擎每次点击前、读字前、一段卡住时都先调这里（Engine.clear_popup）。认的是窗里那行字（模板 net_popup），
    刚弹出时按钮是「00:03」倒数、点不动（2026-12-11 22:44 窗挡着一路点了 20 下都没反应），等它变成「确认」再点。
    维护弹窗是另一行字，不归这里管（check_maintenance）。返回点了的位置；没有断线窗返回 None。"""
    if not e.see("net_popup", frame=frame):
        return None
    for _ in range(24):
        m = e.see("net_confirm", frame=frame)
        if m:
            e.tap(m.x, m.y, "断线确认")
            e.sleep(2)
            return m.x, m.y
        e.sleep(0.5)
        frame = e.frame()
        if not e.see("net_popup", frame=frame):
            return None                       # 自己没了
    e.log("断线窗的按钮 12 秒还没变成「确认」", "warn")
    return None


def ensure_running(e: Engine) -> bool:
    """游戏没在前台就拉起来（用 monkey，不依赖 launcher 图标）。返回是否刚拉起。"""
    if e.dev.foreground_package() == PACKAGE:
        e.note("游戏已经在前台")
        return False
    if e.dev.reclaim(PACKAGE):               # 交还：接管时搬到手机屏幕上的游戏原样搬回来（不重新登录）
        e.note("交还：游戏从手机屏幕原样搬回后台屏幕")
        return False
    e.log("游戏不在前台，启动它")
    e.dev.start_app(PACKAGE)
    e.sleep(3)
    # 模拟器从面板切回来可能只是恢复已有的主页，这时不会再出现标题页。
    if getattr(e.dev, "emulator", False) and e.see("home"):
        return False
    return True


def _at_title(e: Engine, frame) -> bool:
    """公告下面可能是标题页，右上角是切换帐号，不能当内页点小房子。"""
    return bool(e.see("notice_header", frame) or e.see("title_enter", frame))


def wake_home(e: Engine, tries: int = 3) -> bool:
    """主页会进入「观赏模式」把 UI 全藏起来；点空白能唤回来。

    2026-12-14 平板：(250, 200) 在界面露着的主页上是左上角的名牌，点中就进自己的帐号页。主页正在露出来的那一下
    认不出来，所以隔一会儿再看一眼，两次都不是主页才点。"""
    for _ in range(tries):
        if e.see("home"):
            return True
        e.sleep(0.6)
        frame = e.frame()
        if e.see("home", frame):
            return True
        if _at_title(e, frame):
            return False
        e.tap(*BLANK, "点空白唤回界面")
        e.sleep(1.2)
    return bool(e.see("home"))


def leave_account(e: Engine, frame=None, text: str | None = None) -> bool:
    """自己的帐号页（2026-12-14 平板 20:17：「点空白唤回界面」点在主页名牌上进来的，之后每 5 秒点一下空白都落在这页里，
    强制重启后又重复一遍）：右上是小房子，点它回主页。text：调用的人已经把 ACCOUNT_ROI 认过了就传进来。"""
    text = e.ocr_spots([ACCOUNT_ROI], frame) if text is None else text
    if "帐号资讯" not in text:
        return False
    e.log("停在帐号页（点到了主页左上的名牌），点小房子回主页", "warn")
    e.tap(*HOME_HOUSE, "帐号页回主页")
    e.sleep(2)
    return True


# 周年活动横幅的繁体字和简体字会混在一起，「今日不再顯示」也可能漏字。
# 先核对右上角关闭图标，再读四个活动入口。只点关闭图标。
_ANNIV_ROIS = [(385 + i * 450, 1142, 425, 119) for i in range(4)]
_ANNIV_WORDS = ("特殊召唤", "幸运刮刮乐", "活动关卡", "体验关卡")
_ANNIV_TABLE = str.maketrans("喚運樂動關體驗", "唤运乐动关体验")


def _anniversary_x(e: Engine, frame):
    cross = e.see("anniversary_close", frame)
    if not cross or cross.brightness < 0.85:
        return None
    text = "".join(e.ocr_spots(_ANNIV_ROIS, frame).split()).translate(_ANNIV_TABLE)
    return cross if sum(word in text for word in _ANNIV_WORDS) >= 3 else None


def is_banner(e: Engine, frame=None, text: str | None = None) -> bool:
    """活动 banner：认得的标题，或左下有「今日不再显示」（2026-12-05 新出的「周年前夜祭」banner 标题没见过）。"""
    text = e.ocr_spots(BANNER_SPOTS, frame) if text is None else text
    return (any(t in text for t in BANNER_TEXTS) or "今日不再显示" in text
            or _anniversary_x(e, frame) is not None)


def close_banner(e: Engine, frame=None, text: str | None = None) -> bool:
    """text：调用的人已经把 BANNER_SPOTS 那两块认过了就传进来，省得再认一遍。"""
    frame = e.frame() if frame is None else frame
    text = e.ocr_spots(BANNER_SPOTS, frame) if text is None else text
    if any(t in text for t in BANNER_TEXTS) or "今日不再显示" in text:
        target = BANNER_X
    else:
        first = _anniversary_x(e, frame)
        if first is None:
            return False
        e.sleep(0.25)
        current = _anniversary_x(e, e.frame())
        if not current or abs(first.x - current.x) > 10 or abs(first.y - current.y) > 10:
            return False
        target = current.x, current.y
    e.tap(*target, "关活动 banner")
    e.sleep(1.5)
    return True


def settle_home(e: Engine) -> None:
    """活动 banner / 奖励窗有时在主页露出来几秒后才弹（2026-11-26 登录、2026-12-05 强制重启后都见过），多看两眼。"""
    for _ in range(3):
        e.sleep(2.5)
        frame = e.frame()
        text = e.ocr_spots([HINT_ROI, ATTEND_TITLE_ROI, *BANNER_SPOTS, ACCOUNT_ROI], frame)
        if close_banner(e, frame, text):
            continue
        if "请点击任一处" in text:
            e.tap(*LOGIN_TAP_ANY, "关奖励弹窗")
        elif "每日出席活动" in text:
            e.tap(*DAILY_ATTEND_X, "关每日出席")
        else:
            leave_account(e, frame, text)


HOME_SPOTS = [HINT_ROI, DIALOG_ROI, (1000, 360, 560, 90), ACCOUNT_ROI, MAIL_TITLE_ROI]   # 回主页路上要认的：奖励窗、系统讯息弹窗、标题页、竞技场结算、搜集物资窗标题、帐号页、信箱窗
LOGIN_SPOTS = [HINT_ROI, DIALOG_ROI, ATTEND_TITLE_ROI, WEEK_TITLE_ROI, *BANNER_SPOTS, GIFTS_TITLE_ROI, ACCOUNT_ROI]
VIEW_MODE_S = 60        # 主页静置这么久才会进观赏模式；刚点过屏幕的这段时间里不用去点空白


def close_login_popups(e: Engine, rounds: int = 16) -> bool:
    """登录后的一串弹窗：7 天登录 → 每日出席 → 通行证 → 活动 banner。

    2026-12-14 平板 20:17：以前每一圈认不出主页就先点一下 (250, 200)，主页加载出来的那一下正好点在名牌上，进了帐号页。
    刚登录的主页不会是观赏模式（静置 60 秒才进），所以这里只在 60 秒没点过屏幕、画面上又什么都认不出时才点空白。"""
    touched = time.monotonic()
    for _ in range(rounds):
        frame = e.frame()
        if e.see("home", frame):
            return True
        if e.see("net_confirm", frame=frame):
            touched = time.monotonic()
            net_ok(e)
            e.sleep(1.5)
            continue
        if e.see("notice_header", frame):
            # 强制重启和断线重登也会先出现游戏公告，不能把公告正文当登录奖励或活动广告。
            m = _wait_title(e)
            e.tap(m.x, m.y, "标题页进入游戏")
            touched = time.monotonic()
            e.sleep(4)
            continue
        text = e.ocr_spots(LOGIN_SPOTS, frame)
        known = True
        if "请点击任一处" in text:
            e.tap(*LOGIN_TAP_ANY, "关奖励弹窗")
            e.sleep(1.5)
        elif "每日出席活动" in text:
            e.tap(*DAILY_ATTEND_X, "关每日出席")
            e.sleep(1.5)
        elif "是否重新登入" in text:
            e.tap(*RELOGIN_CANCEL, "取消重新登入")
            e.sleep(1.5)
        elif "进入游戏" in text:
            e.tap(*TITLE_ENTER, "标题页进入游戏")
            e.sleep(4)
        elif close_banner(e, frame, text):
            pass
        elif "丰饶祭典" in text or "登入奖励" in text:
            e.tap(*WEEK_X, "关 7 天登录页")
            e.sleep(1.5)
        elif "特惠礼包" in text:
            # 11-27 05:01 登录后直接弹进了商城「特惠礼包」页，点空白没用；只按返回，商城里什么都不点
            e.log("登录后停在特惠礼包页，按返回退出")
            e.dev.back()
            e.sleep(2)
        elif leave_account(e, frame, text):
            pass
        else:
            known = False
            if time.monotonic() - touched >= VIEW_MODE_S:
                if wake_home(e, tries=1):
                    return True
                touched = time.monotonic()
            else:
                e.sleep(2)
        if known:
            touched = time.monotonic()
    return bool(e.see("home"))


def close_profile(e: Engine, frame=None) -> bool:
    """好友资料页（2026-11-29 22:30 点屏幕中间点到好友那一行弹出来的）：点右上 X 关掉。"""
    text = e.ocr_text(PROFILE_TABS_ROI, frame=frame)
    if "玩家资讯" not in text or "队伍情报" not in text:
        return False
    e.log("停在好友资料页，点 X 关掉", "warn")
    e.tap(*PROFILE_X, "关好友资料页")
    e.sleep(1.5)
    return True


def _go_home(e: Engine, tries: int = 6) -> None:
    """从任意内页回主页：先关掉挡路的奖励窗，再点小房子，实在不行按返回。"""
    for i in range(tries):
        if wake_home(e, tries=1):
            return
        frame = e.frame()
        if _at_title(e, frame):
            raise StepFailed("停在标题页，不是内页")
        text = e.ocr_spots(HOME_SPOTS, frame)
        if "请点击任一处" in text:
            e.tap(1280, 400, "关奖励窗")
            e.sleep(1.5)
            continue
        if "搜集物资" in text:                 # 2026-12-10 22:46：辉煌航迹宝箱的窗挂着，小房子点不到
            e.tap(*COLLECT_X, "关掉搜集物资")
            e.sleep(1.5)
            continue
        if e.see("net_confirm", frame=frame):
            net_ok(e)
            e.sleep(1.5)
            continue
        if "是否关闭游戏" in text:
            e.tap(1081, 1045, "取消退出游戏")
            e.sleep(1.2)
            continue
        if "是否重新登入" in text:
            e.tap(*RELOGIN_CANCEL, "取消重新登入")
            e.sleep(1.2)
            continue
        if "是否要进行签到" in text:           # 2026-12-06 07:17：签到确认窗挂着，小房子在它后面点不到
            e.tap(*SIGNIN_CANCEL, "取消签到确认窗")
            e.sleep(1.5)
            continue
        if "进入游戏" in text:
            raise StepFailed("停在标题页，不是内页")
        if leave_account(e, frame, text):
            continue
        if "信箱" in text and "信箱" in e.ocr_text(MAIL_TITLE_ROI, frame):    # 信箱是个窗，没有小房子：点它右上的 X
            e.tap(*MAIL_X, "关信箱")
            e.sleep(1.5)
            continue
        if close_profile(e, frame):
            continue
        skip = next(((x, y) for t, x, y in e.ocr_boxes(TRIAL_SKIP_ROI, frame) if "skip" in t.lower()), None)
        if skip:                                # 卡住的战斗（2026-11-28 初始试炼）：小房子点不动，先 Skip
            e.log("停在没结束的战斗画面，点 Skip 跳过", "warn")
            e.tap(skip[0], skip[1], "Skip")
            e.sleep(6)
            continue
        if _leave_trial_result(e, frame):
            continue
        if "获得积分" in text:                 # 竞技场结算页（2026-12-01 停在这页，小房子点不动）：点右下退出
            e.tap(2463, 1438, "退出竞技场结算")
            e.sleep(3)
            continue
        frame = e.frame()
        if e.see("home", frame):                # 认字的这一会儿主页已经出来了：别点小房子，主页上那个位置是信箱图标
            return                              # （2026-12-14 平板：关掉信箱后又点开，来回绕了三圈才靠返回键出去）
        if _at_title(e, frame):
            raise StepFailed("停在标题页，不是内页")
        e.tap(*HOME_HOUSE, "右上小房子回主页")
        e.sleep(2)
        if i == 2:
            # 有些二级页（如公会大厅）的小房子不响应，用返回键退一层
            e.dev.back()
            e.sleep(1.5)
    e.dev.back()
    e.sleep(1.5)
    if not wake_home(e, tries=2):
        raise StepFailed("回不到主页")


def go_home(e: Engine, tries: int = 6) -> None:
    """回主页；试了一圈还回不去就报 HomeLost，引擎会强制重启游戏、从头回到主页再做这一段（保底，2026-12-04）。"""
    try:
        _go_home(e, tries)
    except HomeLost:
        raise
    except StepFailed as x:
        raise HomeLost(str(x)) from x


def restart_game(e: Engine) -> None:
    """网络卡死：杀掉游戏重新打开，回到主页。"""
    e.dev.stop_app(PACKAGE)
    e.sleep(2)
    e.dev.start_app(PACKAGE)
    e.sleep(8)
    if not close_login_popups(e, rounds=40):    # 标题页、断线确认、登录奖励它都会处理
        raise StepFailed("重启后没有回到主页")
    settle_home(e)                              # 2026-12-05 08:17：重启进主页后「周年前夜祭」banner 晚几秒才弹


# --------------------------------------------------------------------------- segments
UPDATE_ROI = (780, 400, 1020, 820)          # 「软更新资讯」弹窗：标题 + 正文 + 「稍后 / 立即下载」两个按钮


def res_update(e: Engine, frame=None) -> bool:
    """樱境 2026-12-11 19:56：开游戏后弹「软更新资讯 / 游戏资源有新版本 … 档案大小 63.3 MB」，「稍后 / 立即下载」。
    旧代码不认识，等 150 秒标题页、强制重启后一直点空白。点「立即下载」，下载完会自己回到标题页。"""
    boxes = e.ocr_boxes(UPDATE_ROI, frame)
    if not any("更新" in t for t, _, _ in boxes):
        return False
    for text, x, y in boxes:
        if "立即" in text:                  # 正文里也有「是否下载游戏档案」，只认按钮
            e.sleep(1)                      # 樱境 2026-12-11 20:11：窗刚弹出就点没反应
            e.tap(x, y, "游戏资源更新：立即下载")
            return True
    return False


def _notice_switch(e: Engine, frame) -> tuple[int, int] | None:
    """只认游戏公告左下的 OFF 整行。开关在文字左边，载入完成时中心从 y≈1219 移到 y≈1382。"""
    header = e.see("notice_header", frame)
    if not header or header.brightness <= e.DIM:
        return None
    off = e.see("notice_off", frame)
    if off and off.brightness > e.DIM:
        return off.x - 71, off.y
    return None


def _handle_notice(e: Engine, taps: int) -> int:
    """载入中只试一次，余下的机会留给加载完成后仍挡着标题的公告。"""
    pos = _notice_switch(e, e.frame())
    e.sleep(1)
    if not pos or (taps and pos[1] < 1300):
        return taps
    frame = e.frame()
    current = _notice_switch(e, frame)
    if not current or abs(current[1] - pos[1]) >= 8 or e.busy(frame):
        return taps                         # 已移位、变 ON、被遮挡或消失，放弃原来的落点
    if taps >= 3:
        raise StepFailed("游戏公告仍未关闭，请检查左下角的「自动关闭」开关")
    e.tap(*current, "开启游戏公告自动关闭")
    e.sleep(3)                              # 载入时点了可能过几秒才生效，不能连点
    return taps + 1


def _wait_title(e: Engine):
    """等标题页；公告只开左下「自动关闭」，绝不点可能落在「切换帐号」上的 X。"""
    budget, taps = 150.0, 0
    notice_taps = 0
    while budget > 0:
        started = time.monotonic()
        try:
            name, m = e.wait(["net_confirm", "notice_header", "title_enter"],
                             timeout=min(20, budget), what="标题页「进入游戏」")
        except StepFailed:
            budget -= 20
            # 樱境 2026-12-11 20:11：第一次点了窗没走（弹窗还在动画里），窗还在就再点，最多 5 次
            frame = e.frame()
            if taps < 5 and not e.see("notice_header", frame) and res_update(e, frame):
                taps, budget = taps + 1, 600.0
                e.note("游戏资源有新版本，已点立即下载")
                continue
            if budget <= 0:
                raise
            continue
        if name == "title_enter":
            return m
        if name == "notice_header":
            notice_taps = _handle_notice(e, notice_taps)
            budget -= max(1, time.monotonic() - started)
            continue
        net_ok(e)
        e.sleep(2)
    raise StepFailed("游戏公告未消失，未看到「进入游戏」，请检查左下角的「自动关闭」开关")


def boot(e: Engine) -> None:
    with e.step("launch"):
        fresh = ensure_running(e)
        e.sleep(2)

    with e.step("title"):
        # 已经在游戏里（比如刚手动玩过、停在某个内页）：先点空白/回主页认一下
        # 刚拉起的游戏一定先到标题页，直接等；别点小房子（标题页那个位置是「切换账号」）
        if not fresh and wake_home(e, tries=3):
            e.note("已经在主页，跳过标题页", skipped=True)
        else:
            recovered = False
            try:
                # 标题页右上「切换账号」正好在小房子的位置，先认出标题页就别去点小房子
                if fresh or _at_title(e, e.frame()):
                    raise StepFailed("标题页")
                go_home(e, tries=4)
                recovered = True
            except StepFailed:
                pass
            if recovered:
                e.note("游戏已经开着，从内页回到了主页", skipped=True)
            else:
                m = _wait_title(e)
                e.tap(m.x, m.y, "进入游戏")
                e.sleep(5)
                if not close_login_popups(e):
                    raise StepFailed("登录弹窗之后没有回到主页")

    with e.step("login"):
        if not wake_home(e):
            if not close_login_popups(e):
                raise StepFailed("登录弹窗之后没有回到主页")
            e.note("登录弹窗已清完")
        else:
            e.note("没有登录弹窗", skipped=True)

    with e.step("home"):
        settle_home(e)
        if not wake_home(e):
            go_home(e, tries=4)                 # 2026-12-14 平板：这时多半是点到名牌进了帐号页；回不去报 HomeLost，引擎强制重启


# --------------------------------------------------------------------------- tiny tools
def tap_text(e: Engine, roi: tuple[int, int, int, int], needle: str,
             label: str = "") -> tuple[int, int] | None:
    """在 ROI 里找一段含 needle 的文字，点它的中心。找不到返回 None。"""
    for text, cx, cy in e.ocr_boxes(roi):
        if needle in text:
            e.tap(cx, cy, label or needle)
            return cx, cy
    return None


def has_text(e: Engine, roi: tuple[int, int, int, int], needle: str) -> bool:
    return any(needle in text for text, _, _ in e.ocr_boxes(roi))


def close_congrats(e: Engine) -> bool:
    """「Congratulations / 请点击任一处」这类大奖励窗：点一下就走。"""
    for attempt in range(3):
        if not has_text(e, (600, 900, 1400, 700), "请点击任一处"):
            return attempt > 0
        e.tap(1280, 400, "关奖励窗")
        e.sleep(1.8)
    if has_text(e, (600, 900, 1400, 700), "请点击任一处"):
        raise StepFailed("奖励窗仍未关闭")
    return True


def _navigate(e, point, label, source, roi, titles, timeout=10):
    """只用于无消耗的页面切换。迟到的目标页优先，未知画面只等不点。"""
    for attempt in range(3):
        if attempt:
            frame = e.settled_frame()
            text = _page_text(e, roi, frame)
            if hit := next((title for title in titles if title in text), None):
                return hit
            if not source(frame):
                return _wait_texts(e, roi, titles, timeout=timeout)
        e.tap(*point, label)
        if hit := _wait_texts(e, roi, titles, timeout=timeout):
            return hit
    return None


def _open_text(e, source_roi, button, label, target_roi, titles, timeout, fallback=None):
    """重试时重新定位文字，坐标备用点只允许首次使用。"""
    for attempt in range(3):
        if attempt:
            frame = e.settled_frame()
            text = e.ocr_text(target_roi, frame)
            if any(t in text for t in titles):
                return True
            hit = next(((x, y) for t, x, y in e.ocr_boxes(source_roi, frame) if button in t), None)
            if not hit:
                return False
            e.tap(*hit, label)
        elif not tap_text(e, source_roi, button, label):
            if not fallback:
                return False
            e.tap(*fallback, f"{label}（按坐标）")
        if _wait_texts(e, target_roi, titles, timeout=timeout):
            return True
    return False


# --------------------------------------------------------------------------- segments
def _open_friends(e: Engine) -> None:
    open_from_home(e, HOME_FRIENDS, "好友", "好友", icon_text="福利", icon_at=(2328, 342))


def friends(e: Engine) -> None:
    # 每一步做不做看面板「配置」栏的勾（e.wants）；没勾的那步跳过，后面的步自己先把页面打开
    if e.wants("give"):
        with e.step("give"):
            _open_friends(e)
            if tap_text(e, (1450, 1320, 1000, 180), "赠送", "一键赠送"):
                e.note("已给全部好友赠送体力")
                e.sleep(2)
            else:
                e.note("没有一键赠送按钮", skipped=True)

    if e.wants("claim"):
        with e.step("claim"):
            if not e.wants("give"):
                _open_friends(e)
            if tap_text(e, (1750, 1320, 800, 180), "领取", "一键领取体力"):
                e.sleep(2)
                close_congrats(e)
                e.note("已领取好友送的体力")
            else:
                e.note("没有可领取的好友体力", skipped=True)

    with e.step("back"):
        go_home(e)


def mail(e: Engine) -> None:
    with e.step("claim"):
        # 没有可领的邮件时「一键领取」是灰的，认出来只有「键领取」（2026-12-15 平板 07:41 被当成没进信箱页）
        open_from_home(e, HOME_MAIL, "信箱", ["一键领取", "键领取"], title_roi=(1900, 1330, 600, 150),
                       icon_text="召唤", icon_at=(2481, 339))
        got = 0
        for _ in range(4):
            if not tap_text(e, (1950, 1320, 600, 180), "一键领取", "一键领取邮件"):
                break
            got += 1
            e.sleep(3)
            close_congrats(e)
            e.sleep(1)
            for _ in range(2):
                if has_text(e, (600, 900, 1400, 700), "请点击任一处"):
                    e.tap(1280, 400, "关奖励窗")
                    e.sleep(1.5)
        e.note(f"邮件领取了 {got} 轮" if got else "没有可领取的邮件", skipped=not got)

    with e.step("back"):
        go_home(e)


def _open_summon(e: Engine) -> None:
    open_from_home(e, HOME_SUMMON, "召唤", "常驻", title_roi=(300, 1180, 700, 160))
    if not tap_text(e, (300, 1180, 700, 160), "常驻", "常驻页签"):
        raise StepFailed("召唤页没有「常驻」页签")
    e.sleep(2)


def _summon_page(e: Engine, name: str, max_swipes: int = 3) -> None:
    """底部那排召唤卡：找不到就往左滑，滑到头再往回滑。
    卡片会多会少、顺序会变（2026-12-09 周年庆多了梦幻召唤 / 新手召唤，英雄召唤被挤出第一屏，装备召唤排到它左边）。"""
    roi = (0, 1330, 2560, 260)
    swipes = max(max_swipes, 3)
    for i in range(2 * swipes + 1):
        if tap_text(e, roi, name, name):
            e.sleep(3.5)
            return
        if i < swipes:
            e.dev.swipe(2200, 1415, 900, 1415, 500)
        else:
            e.dev.swipe(900, 1415, 2200, 1415, 500)
        e.sleep(1.5)
    raise StepFailed(f"找不到「{name}」卡片")


# 召唤页右侧「下次免费召唤 02:11:32」、结果页底部「再转1次 / 确认」、召唤阵右上「跳过」、奖励窗「请点击任一处」
SUMMON_SPOTS = [(2120, 690, 420, 120), (1020, 1310, 600, 120), (2300, 100, 220, 110), HINT_ROI]


def _finish_summon(e: Engine, rounds: int = 14) -> None:
    """翻牌 → 召唤阵跳过 → 结果页确认 → 回到召唤页。"""
    for _ in range(rounds):
        frame = e.frame()
        text = e.ocr_spots(SUMMON_SPOTS, frame)
        if "下次免费召唤" in text:
            return
        if "再转1次" in text or "确认" in text:
            e.tap(1499, 1374, "确认结果")
            e.sleep(3)
        elif "跳过" in text:
            e.tap(2374, 148, "跳过召唤动画")
            e.sleep(2)
        elif "请点击任一处" in text:
            e.tap(1280, 400, "关奖励窗")
            e.sleep(2)
        else:
            e.tap(1280, 800, "点一下翻牌 / 快进")
            e.sleep(2)
    raise StepFailed("召唤动画没有走完")


def _one_free_summon(e: Engine, name: str, max_swipes: int) -> None:
    _summon_page(e, name, max_swipes)
    text = e.ocr_text((1800, 500, 760, 260))
    if "下次免费" in text:
        e.note(f"{name}今天免费次数已用完", skipped=True)
        return
    if "免费" not in text:
        e.note(f"{name}没有免费次数", skipped=True)
        return
    e.tap(2210, 628, "免费召唤")
    e.sleep(3)
    _finish_summon(e)
    e.note(f"{name}免费一抽完成")


TICKET_HELP = (1459, 122)              # 英雄召唤页顶栏第二格「单抽券数量」右边的小圆问号（很小，用户 2026-11-27）
TICKET_SOURCE_ROI = (580, 760, 1420, 140)   # 获取途径窗第一栏「讨伐 6-5… 可取得数量1/1」+「前往取得」
TICKET_GO = (1793, 829)                # 第一栏「前往取得」（第二栏是荣耀市集，不点）
TICKET_SOURCE_X = (2004, 415)          # 获取途径窗右上 X
TICKET_STAMINA_ROI = (1080, 95, 240, 60)    # 讨伐关卡页顶栏「92 / 200」（和降临关卡页位置不同）
TICKET_DROP_ROI = (1990, 1000, 120, 90)     # 掉落数量「1/1」→ 扫完「0/1」
TICKET_SWEEP1 = (1886, 1242)           # 「掃蕩」12 体力（繁体字 OCR 读不出，按坐标点；旁边「扫荡五次」60 体力，绝不点）
TICKET_COST = 12


def _ticket_left(e: Engine) -> int | None:
    m = re.search(r"可取得数量\D*(\d+)\s*/\s*\d+", e.ocr_text(TICKET_SOURCE_ROI))
    return int(m.group(1)) if m else None


def _ticket_stamina(e: Engine) -> int | None:
    boxes = sorted(e.ocr_boxes(TICKET_STAMINA_ROI), key=lambda b: b[1])
    nums = [t for t, _, _ in boxes if t.isdigit()]
    return int(nums[0]) if nums else None


def _ticket_drop_left(e: Engine) -> int | None:
    nums = e.ocr_ints(TICKET_DROP_ROI)
    return nums[0] if nums else None


def _on_ticket_stage(e: Engine) -> bool:
    text = e.ocr_text(STAGE_ROI)
    return has_text(e, (40, 40, 260, 140), "关卡") and "扫荡五次" in text and str(TICKET_COST) in text


def _hero_ticket(e: Engine) -> None:
    """英雄召唤页：问号 → 讨伐「前往取得」→ 关卡页「掃蕩」一次（12 体力换 1 张单抽券，每天 1 次）。
    体力先花这里再打降临（用户 2026-11-27）；做没做看游戏里的「可取得数量 n/1」。"""
    for attempt in range(3):
        if attempt:
            frame = e.settled_frame()
            if "前往取得" in e.ocr_text(TICKET_SOURCE_ROI, frame):
                break
            if "召唤" not in e.ocr_text((40, 40, 620, 170), frame) or "常驻" not in e.ocr_text((300, 1180, 700, 160), frame):
                raise StepFailed("不在常驻召唤页，停止补点问号")
        with e.allow_spend("召唤页顶栏的问号，和别的页面金币「+」同一个位置，不是购买"):
            e.tap(*TICKET_HELP, "单抽券问号")
        if _wait_text(e, TICKET_SOURCE_ROI, "前往取得", timeout=8):
            break
    else:
        raise StepFailed("点问号后没有弹出单抽券获取途径")
    left = _ticket_left(e)
    if left == 0:
        e.tap(*TICKET_SOURCE_X, "关获取途径窗")
        e.sleep(1.5)
        e.note("今天的讨伐单抽券已领过", skipped=True)
        return
    e.tap(*TICKET_GO, "讨伐「前往取得」")
    end = time.monotonic() + 15
    retries = 0
    while not _on_ticket_stage(e):
        if time.monotonic() > end:
            if retries >= 2 or not has_text(e, TICKET_SOURCE_ROI, "前往取得"):
                raise StepFailed("没有进到讨伐关卡页")
            e.tap(*TICKET_GO, "讨伐「前往取得」（再点）")
            retries += 1
            end = time.monotonic() + 15
        e.sleep(1)
    if _ticket_drop_left(e) == 0:
        e.note("今天的讨伐单抽券已领过", skipped=True)
        return
    before = _ticket_stamina(e)
    if before is not None and before < TICKET_COST:
        e.note(f"体力 {before} 不够 {TICKET_COST}，今天的单抽券没扫（下次登录再试）", skipped=True)
        return
    e.tap(*TICKET_SWEEP1, "掃蕩一次")
    # 2026-12-09（2.3.0 周年庆）：结果窗多了「额外获得」一栏，奖励一行行滚完才出「扫荡完成」，网络慢时 11 秒多；以前只等 10 秒
    if not _wait_text(e, SWEEP_RESULT_ROI, "扫荡完成", timeout=SWEEP_RESULT_WAIT_S):
        raise StepFailed("点了掃蕩没有出现「扫荡完成」（体力不够或没点中）")
    e.sleep(0.7)
    _dismiss_sweep(e, SWEEP_CLOSE)
    after = _ticket_stamina(e)
    e.note(f"讨伐掃蕩一次，单抽券 +1（体力 {before} → {after}）")


def summon(e: Engine) -> None:
    if e.wants("ticket"):
        with e.step("ticket"):
            _open_summon(e)
            _summon_page(e, "英雄召唤", 0)
            _hero_ticket(e)
            go_home(e)

    if e.wants("hero"):
        with e.step("hero"):
            _open_summon(e)
            _one_free_summon(e, "英雄召唤", 0)

    if e.wants("equip"):
        with e.step("equip"):
            if not e.wants("hero"):
                _open_summon(e)
            _one_free_summon(e, "装备召唤", 3)

    with e.step("back"):
        go_home(e)


SWEEP_RESULT_WAIT_S = 30        # 点了扫荡后等结果窗出「扫荡完成」最多多久（扫五次 + 额外获得要滚十几秒）


CONTRACT_LEFT_ROI = (1260, 88, 184, 74)   # 顶栏右对齐，给五位数和千分符留足空间，避开左右图标
# 2026-12-27：240 只是每天自己回充的上限，游戏送的点数会叠在上面（实测 330 / 530 / 564 / 1664）。
# 1.0.12 按 240 封顶，530 点那天三次都报「读不出契约额度」。这里只拦明显不是额度的数（主页同一位置是金币数）。
CONTRACT_LEFT_MAX = 99999


def _contract_left(e: Engine) -> int | None:
    for _ in range(3):
        # 固定方向读数由新引擎提供。旧本体单独更新游戏包时仍用原来的识别接口。
        raw = getattr(e, "ocr_upright", e.ocr_text)(CONTRACT_LEFT_ROI)
        raw = re.sub(r"[,，\s]", "", raw)
        if re.fullmatch(r"\d{1,9}", raw):
            return int(raw)
        e.sleep(1)
    return None


def contract(e: Engine) -> None:
    """兼容旧开关。十连按场次限制，单抽按游戏日限制。"""
    mode = str(e.option("contract_ten_only", False)).lower()
    with e.step("draw"):
        if mode not in ("false", "true", "single"):
            raise StepFailed("无法确认契约抽卡方式，请重新选择")
        if mode == "single" and e.done_today("contract_single"):
            e.note("今天已尝试单抽，保留其余契约点", skipped=True)
        elif "contract" in e.attempted:
            e.note("本场已尝试抽卡，不重复抽卡，请在游戏内核对余额", skipped=True)
        else:
            _draw_contract(e, once=mode != "false", single=mode == "single")

    with e.step("back"):
        go_home(e)


def _draw_contract(e: Engine, once: bool, single: bool = False) -> None:
    # 认不出契约页就别读额度：主页同一位置是金币数
    open_from_home(e, (1082, 1480), "契约", "契约", title_roi=(40, 40, 400, 170))
    e.sleep(1.5)
    left = _contract_left(e)
    if left is None or not 0 <= left <= CONTRACT_LEFT_MAX:
        raise StepFailed("读不出契约额度")
    required = 20 if single else 200
    if once and left < required:
        e.note(f"契约额度 {left}，不足 {required} 点，保留到下场", skipped=True)
        return
    start, spent, misses = left, 0, 0
    while left >= 20 and misses < 3:
        if misses and (not has_text(e, (40, 40, 400, 170), "契约") or _contract_left(e) != left):
            raise StepFailed("无法确认契约页和抽卡额度，停止重试")
        cost = 200 if not single and left >= 200 else 20
        if once:
            # 先记再点，避免点击已送达但结果回传失败时再次扣点。
            e.mark_attempted("contract")
            if single:
                e.mark_today("contract_single")
        e.tap(*((2144, 1132) if cost == 200 else (2147, 1018)), "抽卡十次" if cost == 200 else "抽卡")
        e.sleep(3)
        for _ in range(3):
            if _wait_texts(e, (600, 900, 1400, 700), ["请点击任一处"], timeout=4):
                e.sleep(0.5)
                e.tap(1280, 400, "关碎片结算")
                e.sleep(1.8)
        now = _contract_left(e)
        if now is not None and now <= left - cost + 2 and (not once or now >= left - cost - 2):
            spent += left - now
            left, misses = now, 0
            if once:
                break
        elif once or now != left:
            raise StepFailed("抽卡后无法确认契约额度，不重复抽卡")
        else:
            misses += 1
            e.log(f"这下没抽上（额度读成 {now}，抽前 {left}），再试")
    if misses:
        raise StepFailed("抽卡后契约额度一直没有变化")
    e.note(f"契约额度 {start} → {left}（花了约 {spent}）" if spent else f"契约额度 {start}，不够一次抽卡",
           skipped=not spent)


# 宴席两场（北京时间）：在自己的时段内能花钻邀好友；过了时段只能免费吃 120。右场按左场坐标右移 1000 推算
BANQUET = {
    "left": {"name": "左场", "window": ((6, 10), (13, 59)), "btn": (961, 1055), "plus": (617, 1225),
             "roi": (400, 850, 1100, 300)},
    "right": {"name": "右场", "window": ((14, 0), (6, 0)), "btn": (1961, 1055), "plus": (1617, 1225),
              "roi": (1400, 850, 1100, 300)},
}
FRIEND_PANEL_X = (2499, 250)
BANQUET_PRICE = {4: 31}             # 邀满 4 位：168 体力 / 31 钻（只支持 0 或 4）


def _in_window(now, window) -> bool:
    (h1, m1), (h2, m2) = window
    t, start, end = now.hour * 60 + now.minute, h1 * 60 + m1, h2 * 60 + m2
    return start <= t <= end if start <= end else (t >= start or t <= end)


def banquet_phase(now, side: str) -> str:
    """这一场在今天（05:00 换日）是 before 还没到 / in 时段内 / after 已过（只能免费吃）。
    右场 14:00–次日 06:00 跨过换日：05:00–14:00 一律算「还没到」，所以右场不会被提前白吃。"""
    t = (now.hour * 60 + now.minute - 5 * 60) % (24 * 60)        # 从 05:00 起算的分钟
    (h1, m1), (h2, m2) = BANQUET[side]["window"]
    start = (h1 * 60 + m1 - 300) % 1440
    end = min((h2 * 60 + m2 - 300) % 1440, 1439) if side == "left" else 1439
    return "before" if t < start else ("in" if t <= end else "after")


def _banquet_side(e: Engine, side: str, want: int) -> str:
    cfg = BANQUET[side]
    text = e.ocr_text(cfg["roi"])
    if "开动" not in text:
        return f"{cfg['name']}今天已经吃过了（或还没开放）"
    phase = banquet_phase(datetime.now(e.GAME_TZ), side)
    if phase == "before":
        return f"{cfg['name']}时段还没到，留到时段内邀好友吃（这次不吃）"
    in_time = phase == "in"
    if want >= 4 and in_time and "免费开动" in text:
        e.tap(*cfg["plus"], f"{cfg['name']}加好友位")
        # 选择好友面板可能弹在另一侧（左场时在右边）：左右两半分别找「一键邀请」（整条太宽会把字拆开）
        halves = [(1280, 1380, 1280, 140), (0, 1380, 1280, 140)]
        found = None
        for tick in range(8):
            found = next((h for h in halves if has_text(e, h, "一键邀请")), None)
            if found:
                break
            if tick in (3, 6) and "免费开动" in e.ocr_text(cfg["roi"]):
                e.tap(*cfg["plus"], f"{cfg['name']}加好友位（再点）")
            e.sleep(1)
        if found:
            e.sleep(0.7)
            hit = tap_text(e, found, "一键邀请", "一键邀请 4 位好友")
            e.sleep(2)
            if hit and hit[0] > 1280:
                e.tap(*FRIEND_PANEL_X, "关掉选择好友")      # 面板在右边会挡住右场按钮，左场实测要关
            elif hit:
                x_box = [(x, y) for t, x, y in e.ocr_boxes((0, 150, 1400, 250)) if t.strip() in ("×", "X", "x")]
                if x_box:
                    e.tap(*x_box[0], "关掉选择好友")
            e.sleep(1.5)
            text = e.ocr_text(cfg["roi"])
            if "开动" not in text or "免费" in text:
                raise StepFailed("未确认宴席邀请成功，先不吃")
        else:
            # 别退回去吃免费：时段内还能重跑，吃了就亏 48 体力（2026-11-26 右场就这么亏的）
            raise StepFailed(f"{cfg['name']}点了加号但没看到选择好友面板，先不吃，留着重跑")
    m = re.search(r"(\d+)\s*开动", text)
    price = int(m.group(1)) if m else 0
    if price and price > BANQUET_PRICE[4]:
        raise StepFailed(f"{cfg['name']}开动要 {price} 钻，超过 31，停下")
    if price:
        with e.allow_spend("宴席邀好友"):       # 连同后面关奖励窗那一下一起放行：奖励窗后面可能还透着带价格的按钮
            e.tap(*cfg["btn"], f"{cfg['name']}{price} 钻开动")
            e.sleep(3)
            close_congrats(e)
    else:
        e.tap(*cfg["btn"], f"{cfg['name']}免费开动")
        e.sleep(3)
        close_congrats(e)
    if price:
        return f"{cfg['name']}已吃（邀 4 位好友，{price} 钻）"
    return f"{cfg['name']}已吃（免费 120{'' if in_time else '，已过时段不能邀好友'}）"


WELFARE_TABS_ROI = (20, 200, 380, 1300)      # 福利页左栏的页签名


def banquet(e: Engine) -> None:
    want = int(e.option("banquet_friends", 0) or 0)
    with e.step("left"):
        # 左栏页签会多会少（2026-12-09 周年庆多了「期间登入奖励」，宴席从第 3 格挪到第 4 格）：按字找，不按坐标点
        open_from_home(e, HOME_WELFARE, "福利", "宴席", title_roi=WELFARE_TABS_ROI)
        if not _open_text(e, WELFARE_TABS_ROI, "宴席", "宴席页签", (400, 350, 2160, 120), ["06:10"], 8):
            raise StepFailed("没进宴席页")
        msg = _banquet_side(e, "left", want)
        e.note(msg, skipped="吃过" in msg or "还没到" in msg)

    with e.step("right"):
        msg = _banquet_side(e, "right", want)
        e.note(msg, skipped="吃过" in msg or "还没到" in msg)

    with e.step("back"):
        go_home(e)


def icon_shown(e: Engine, label: str, near: tuple[int, int]) -> bool:
    """主页图标下面的字在不在。节能档画面是放大一倍的，同一个框有时漏字
    （2026-12-25 荣耀平板：「契约」就在底栏却三次都没读到）：换两种框再读，字的位置仍要在图标附近。"""
    x, y = near
    for dx, dy, w, h in ((200, 130, 400, 300), (400, 130, 800, 300), (200, 60, 400, 200)):
        roi = (max(0, x - dx), max(0, y - dy), w, h)
        if any(label in text and abs(cx - x) <= 200 for text, cx, _ in e.ocr_boxes(roi)):
            return True
    return False


def home_ui_ready(e: Engine, label: str, near: tuple[int, int]) -> bool:
    """要点的图标文字在不在。不在＝主页放久了进了观赏模式：点一下屏幕正中（角色）唤醒再看。"""
    for _ in range(3):
        if icon_shown(e, label, near):
            return True
        if e.see("net_confirm"):        # 2026-12-02 22:45：主页上弹断线窗，点中间点在窗里的字上，点 3 次都没用
            net_ok(e)
            e.sleep(1.5)
            continue
        if close_banner(e):             # 2026-12-05 08:17：「周年前夜祭」banner 盖着主页，点中间点在 banner 上没用
            continue
        # 关活动横幅后有时会进入特惠礼包。商城只按返回，不能点屏幕中间。
        if "特惠礼包" in e.ocr_spots([GIFTS_TITLE_ROI]):
            e.dev.back()
            e.sleep(2)
            continue
        e.tap(*SCREEN_CENTER, "点屏幕中间唤醒界面")
        e.sleep(1.2)
        if close_profile(e):            # 其实不在主页，点中间点开了好友资料：关掉后回主页再找
            go_home(e)
    return icon_shown(e, label, near)


def open_from_home(e: Engine, point: tuple[int, int], label: str, title: str | list[str],
                   title_roi: tuple[int, int, int, int] = (40, 40, 520, 170),
                   icon_text: str | None = None, icon_at: tuple[int, int] | None = None) -> None:
    """从主页点图标进页面：先认出图标文字再点，点完认出目标页才算进去（刚回主页时第一下常被吃掉）。
    icon_text / icon_at：图标自己没字（好友、信箱）或字读不出（公會）时，改认旁边的字。"""
    if not e.see("home"):
        if not icon_shown(e, icon_text or label, icon_at or point):
            go_home(e)              # 停在别的页里：先回主页（别在内页点屏幕中间，会点到东西）
    titles = [title] if isinstance(title, str) else title
    for attempt in range(3):
        if attempt:
            if _wait_texts(e, title_roi, titles, timeout=8):
                return              # 上一下其实点进去了，只是页面出来得慢
            if not icon_shown(e, icon_text or label, icon_at or point):
                # 点过图标后图标不见了＝多半已经在别的页里，不是观赏模式：先回主页，别点屏幕中间
                # （2026-12-05 05:07 契约页出来得慢，点中间点开了「CP补充豪华礼包」购买窗）
                go_home(e)
        if not home_ui_ready(e, icon_text or label, icon_at or point):
            raise StepFailed(f"主页上找不到「{icon_text or label}」")
        e.tap(*point, label)
        if _wait_texts(e, title_roi, titles, timeout=7):
            return
    raise StepFailed(f"点了「{label}」但没进「{title}」页")


def _gift_category(e: Engine, name: str) -> bool:
    """左侧分类栏会滚动，位置不固定：先找，找不到就上下滑着找。"""
    roi = (20, 200, 340, 1380)
    for swipe in (None, (1300, 400), (400, 1300), (400, 1300)):
        for _ in range(3):              # 2026-12-06 08:13：断线窗盖着，左侧栏是糊的，读不出「订阅」
            if not e.see("net_confirm"):
                break
            net_ok(e)
            e.sleep(2.5)
        if swipe:
            e.dev.swipe(180, swipe[0], 180, swipe[1], 400)
            e.sleep(1.5)
        # 只点完整露出来的那一格：露半截在栏边上的点了选不中（2026-11-26「订阅」就是这样）
        hit = next(((x, y) for t, x, y in e.ocr_boxes(roi) if name in t and 300 < y < 1480), None)
        if hit:
            e.tap(*hit, f"{name}分类")
            e.sleep(2)
            return True
    return False


def gifts(e: Engine) -> None:
    with e.step("open"):
        open_from_home(e, HOME_GIFTS, "特惠礼包", "特惠礼包")

    for step_id, cat in (("resource", "资源"), ("diamond", "钻石"), ("subscription", "订阅")):
        if not e.wants(step_id):      # 月卡每日赠礼：配置里勾了才领（以前是选项「有月卡」）
            continue
        with e.step(step_id):
            if not _gift_category(e, cat):
                raise StepFailed(f"左侧栏上下滑了也没找到「{cat}」")
            got = 0
            for i in range(6):
                # 只点「领取」：黄底带价格的是购买（禁区）。第一次多等一会儿，分类页要加载
                if not (_wait_texts(e, (360, 280, 2100, 1400), ["领取"], timeout=6 if i == 0 else 2)
                        and tap_text(e, (360, 280, 2100, 1400), "领取", "领免费赠礼")):
                    break
                got += 1
                # 奖励多的窗（月卡 5 样）图标一个个飞出来，「请点击任一处」十几秒才出现（2026-12-09：等 6 秒没等到，
                # 窗没关就去找下一个「领取」，找不到就收工，同一页后面的赠礼全漏）
                if not _wait_texts(e, (600, 1380, 1400, 200), ["请点击任一处"], timeout=25):
                    raise StepFailed(f"{cat}：点了领取，奖励窗一直没出现「请点击任一处」")
                e.sleep(0.7)
                close_congrats(e)
            e.note(f"{cat}：领了 {got} 份免费赠礼" if got else f"{cat}：今天没有可领的免费赠礼",
                   skipped=not got)

    with e.step("back"):
        go_home(e)


def _guild_enter(e: Engine, keep_signin: bool = False) -> None:
    open_from_home(e, (1684, 1482), "公會", ["大厅", "签到"], title_roi=(400, 80, 1800, 700),
                   icon_text="合成", icon_at=(1497, 1485))
    # 签到页常在公会主界面出来之后才弹（2026-11-27 05:01 就是先认到「大厅」再弹出来），多等几秒
    if _wait_texts(e, SIGNIN_PAGE_ROI, ["尚未签到", "签到记录", "已签到"], timeout=5) and not keep_signin:
        _guild_signin_close(e)


SIGNIN_PAGE_ROI = (1850, 1130, 650, 380)     # 签到页右下「尚未签到 / 请点选格子签到」+「签到记录」
SIGNIN_TITLE_ROI = (1000, 300, 600, 130)     # 签到页中间「公会签到」
SIGNIN_CONFIRM_ROI = (600, 600, 1400, 110)   # 误点到格子后的「是否要进行签到」
SIGNIN_CANCEL = (1120, 1064)
SIGNIN_CLOSE = (2478, 169)                   # 签到页右上 X


SIGNIN_HEAD_ROI = (40, 60, 460, 120)         # 从公会主页点「公会签到」进来的整页：左上「< 公会签到」（这种没有 X，右上是回主页的小房子）


def _guild_signin_close(e: Engine) -> bool:
    """关掉签到页：确认框点取消；自动弹出的签到窗点右上 X，从按钮进来的整页按返回。关掉了任何东西返回 True。"""
    closed = False
    if has_text(e, SIGNIN_CONFIRM_ROI, "签到"):
        e.sleep(0.7)
        e.tap(*SIGNIN_CANCEL, "取消签到确认框（签到留给玩家）")
        e.sleep(1.5)
        closed = True
    for _ in range(3):
        if not (has_text(e, SIGNIN_PAGE_ROI, "签到") or has_text(e, SIGNIN_TITLE_ROI, "签到")):
            break
        if has_text(e, SIGNIN_HEAD_ROI, "签到"):
            e.dev.back()
            e.log("按返回关掉公会签到页")
        else:
            e.tap(*SIGNIN_CLOSE, "关掉公会签到页")
        e.sleep(2)
        closed = True
    return closed


# 公会签到（樱境 2026-12-04 手机实测，recon「公会签到」一节）：6x6 宾果，全公会共用一张、每天 05:00 清空；
# 每人每天点一个空格签到（「是否要进行签到」→ 确认 → 抽一次右边「豪华奖励」），横 / 竖 / 斜连成一条线全公会都能领「n 条连线」奖励。
SIGNIN_CELL0 = (970, 484)                    # 第 1 格中心；格距 135
SIGNIN_PITCH = (135.2, 135.4)
SIGNIN_ENTRY = (1850, 462)                   # 公会主页右上「公会签到」牌子
SIGNIN_OK = (1437, 1062)                     # 「是否要进行签到」的确认
SIGNIN_LINE_ICON = (650, 262)                # 左列最上面那条连线奖励的图标（能领的会排到最上面，带红色礼物角标；领完排到最下面写 COMPLETE）
SIGNIN_LINE_BADGE = (675, 205, 47, 47)       # 那个角标所在的小框
SIGNIN_LINES = ([[(r, c) for c in range(6)] for r in range(6)] + [[(r, c) for r in range(6)] for c in range(6)]
                + [[(i, i) for i in range(6)], [(i, 5 - i) for i in range(6)]])


def _cream(p) -> float:
    p = p.astype(int)
    b, g, r = p[..., 0], p[..., 1], p[..., 2]
    return float(((r > 225) & (g > 220) & (b > 195) & (r - b < 50)).mean())


def _signin_board(e: Engine, frame=None) -> list[list[bool]]:
    """读宾果板：True＝已经有人签了（头像），False＝空格（米白底 + 数字）。空格的左上角是纯米白，头像不是。"""
    f = e.frame() if frame is None else frame
    board = []
    for r in range(6):
        row = []
        for c in range(6):
            x, y = int(SIGNIN_CELL0[0] + c * SIGNIN_PITCH[0]), int(SIGNIN_CELL0[1] + r * SIGNIN_PITCH[1])
            empty = _cream(f[y - 45:y - 20, x - 45:x - 20]) > 0.85 and _cream(f[y - 35:y + 35, x - 35:x + 35]) > 0.6
            row.append(not empty)
        board.append(row)
    return board


def _signin_pick(board: list[list[bool]]) -> tuple[int, int] | None:
    """用户 2026-12-04 定：不用算连线，在两条对角线上挑一个空格，越靠近中心越优先；对角线都满了才挑别的空格（也是越靠中心越好）。"""
    empty = [(r, c) for r in range(6) for c in range(6) if not board[r][c]]
    if not empty:
        return None
    dist = lambda rc: (abs(rc[0] - 2.5) + abs(rc[1] - 2.5), rc)
    diag = [rc for rc in empty if rc[0] == rc[1] or rc[0] + rc[1] == 5]
    return min(diag or empty, key=dist)


def _signin_line_ready(e: Engine) -> bool:
    x, y, w, h = SIGNIN_LINE_BADGE
    b = e.frame()[y:y + h, x:x + w].astype(int)
    return int(((b[..., 2] > 200) & (b[..., 2] - b[..., 1] > 70) & (b[..., 2] - b[..., 0] > 80)).sum()) >= 200


def _signin_result(e: Engine, r: int, c: int) -> str:
    """确认后旧 Chance 可能还在，奖励窗也可能比右下状态晚到。两次核对才允许再选格。"""
    deadline = time.monotonic() + 40
    previous = None
    retries = 0
    regions = [SIGNIN_PAGE_ROI, (930, 1380, 700, 200), SIGNIN_CONFIRM_ROI]
    while time.monotonic() < deadline:
        frame = e.settled_frame()
        # 只在同一画面上判断提示与状态。奖励窗消失后要重新读签到板。
        state = e.ocr_spots(regions, frame)
        if "请点击任一处" in state:
            previous = None
            e.sleep(0.6)
            if "请点击任一处" in e.ocr_spots(regions, e.settled_frame()):
                e.tap(*LOGIN_TAP_ANY, "关豪华奖励窗")
                e.sleep(1.5)
            continue
        if "签到完成" in state:
            result = "done"
        elif "Chance" in state and _signin_board(e, frame)[r][c]:
            result = "chance"
        else:
            result = None
        if result and previous == result:
            return result
        previous = result
        if result:
            e.sleep(3)
            continue
        if retries < 2 and "是否要进行签到" in state:
            e.sleep(1)
            if "是否要进行签到" in e.ocr_spots(regions, e.settled_frame()):
                retries += 1
                e.tap(*SIGNIN_OK, "确认签到（再点）")
                e.sleep(2)
                continue
        e.sleep(0.8)
    raise StepFailed(f"签了第 {r * 6 + c + 1} 格，未能确认签到结果，已停止选格")


def _guild_signin(e: Engine) -> str:
    """在公会主页：打开签到页 → 没签就挑格子签 → 把能领的连线奖励全领 → 返回公会主页。"""
    if not _wait_texts(e, SIGNIN_PAGE_ROI, ["尚未签到", "签到完成", "签到记录"], timeout=2):
        if not _open_text(e, (1650, 360, 450, 160), "签到", "公会签到", SIGNIN_PAGE_ROI,
                          ["尚未签到", "签到完成", "签到记录"], 10, SIGNIN_ENTRY):
            raise StepFailed("点了公会签到，签到页没出来")
    e.sleep(1.5)
    msg = []
    signed = []
    # 2026-12-08 05:09：签完右下是「One More Chance」（抽中再签一次，规则页第 3 条），不是「签到完成」；
    # 有一定概率抽中、也可能连续抽中（用户 2026-12-08）：照样挑格子再签，直到「签到完成」（最多 10 次，防认错死循环）
    while len(signed) < 10 and (has_text(e, SIGNIN_PAGE_ROI, "尚未签到") or has_text(e, SIGNIN_PAGE_ROI, "Chance")):
        board = _signin_board(e)
        cell = _signin_pick(board)
        if cell is None:
            raise StepFailed("签到板上没有空格了")
        r, c = cell
        n = r * 6 + c + 1
        point = (int(SIGNIN_CELL0[0] + c * SIGNIN_PITCH[0]), int(SIGNIN_CELL0[1] + r * SIGNIN_PITCH[1]))
        if n in signed:
            raise StepFailed(f"第 {n} 格刚刚已签到，画面尚未更新，已停止重复选格")
        if not _navigate(e, point, f"签到第 {n} 格",
                         lambda f: _signin_board(e, f) == board and
                         any(w in e.ocr_text(SIGNIN_PAGE_ROI, f) for w in ("尚未签到", "Chance")),
                         SIGNIN_CONFIRM_ROI, ["签到"], 6):
            raise StepFailed(f"点了第 {n} 格，没弹「是否要进行签到」")
        e.sleep(0.7)
        e.tap(*SIGNIN_OK, "确认签到")
        result = _signin_result(e, r, c)
        if not signed:
            msg.append(f"板上原有 {sum(map(sum, board))} 人")
        signed.append(n)
        if result == "done":
            break
        e.log(f"签第 {n} 格抽中 One More Chance，再签一次")
    if signed:
        msg.insert(0, "签到第 " + " / ".join(map(str, signed)) + " 格" + ("（抽中 One More Chance）" if len(signed) > 1 else ""))
        if result != "done":
            raise StepFailed(f"签了第 {' / '.join(map(str, signed))} 格，未确认签到完成")
    else:
        msg.append("今天已经签过")
    got = 0
    for _ in range(7):
        if not _signin_line_ready(e):
            break
        e.tap(*SIGNIN_LINE_ICON, "领连线奖励")
        # 2026-12-06 22:38：奖励窗过了 2.5 秒还没弹，当成没领到，带着奖励窗去关签到页，记成「没回到公会主页」
        if not _wait_texts(e, HINT_ROI, ["请点击任一处"], timeout=10):
            break
        e.sleep(1.2)
        e.tap(*LOGIN_TAP_ANY, "关奖励窗")
        e.sleep(1.8)
        got += 1
        e.sleep(1)
    msg.append(f"领了 {got} 条连线奖励" if got else "没有可领的连线奖励")
    _guild_signin_close(e)
    if not _wait_texts(e, (400, 80, 1800, 700), ["大厅", "大廳"], timeout=8):
        raise StepFailed("关掉签到页后没回到公会主页")
    return "，".join(msg)


def _guild_hall(e: Engine) -> None:
    """点「公会大厅」，等大厅自己的字（贡献奖励 / 初级捐献）出现才算进去；粉色加载动画可能放好几秒。"""
    _guild_signin_close(e)
    if not _open_text(e, (1200, 430, 900, 240), "大厅", "公会大厅", (300, 860, 2100, 260),
                      ["贡献", "初级", "捐献"], 15, (1511, 541)):
        raise StepFailed("点了公会大厅，一直没进去")
    e.sleep(1)


GUILD_MINE_ROI = (1450, 620, 600, 260)       # 公会主页「公会挖矿」水晶旁的字（大厅里这块是公告，没有「挖」）


def _guild_mining(e: Engine, from_hall: bool) -> None:
    """从公会主页（或大厅）进挖矿页，认到左下「可执行…数量」才算进去。
    樱境 2026-12-08 22:40：贡献奖励窗没关掉，返回只关了窗、还在大厅，按坐标点「挖矿」点了个空，
    没进挖矿页就记成「一键领取不在（没有可领的）」。"""
    for i in range(3):
        if i and has_text(e, MINE_COUNT_ROI, "可执行"):
            return
        if not i and from_hall and not has_text(e, GUILD_MINE_ROI, "挖"):
            e.dev.back()
            e.sleep(2.5)
        if not tap_text(e, GUILD_MINE_ROI, "挖", "公会挖矿"):
            # 大厅或贡献弹窗仍在时，不能把公告或宝箱当成挖矿入口。
            if i or not has_text(e, (1200, 430, 900, 240), "大厅"):
                break
            e.tap(1749, 700, "公会挖矿（按坐标）")
        if _wait_texts(e, MINE_COUNT_ROI, ["可执行"], timeout=10):
            e.sleep(1)
            return
    raise StepFailed("点了公会挖矿，一直没进挖矿页")


DONATE_COUNT_ROI = (2100, 1250, 460, 100)   # 大厅右下「捐献次数:2/5」＝今天还剩 2 次（实测点一次 2/5 → 1/5）
DONATE_GOLD_ROI = (2000, 900, 480, 110)     # 第一张卡「初级捐献」右边的「捐献 5000 金币」按钮（中级那张在下面，不点）
DONATE_GOLD_BTN = (2212, 955)
REWARD_ENTRY = (495, 1000)                  # 大厅左边「贡献奖励」
REWARD_VALUE_ROI = (1120, 630, 320, 100)    # 贡献奖励窗「公会今日贡献值 1950」
REWARD_CHESTS = {1000: 1720, 800: 1478, 500: 1235, 100: 995}
REWARD_CHEST_Y = 838
REWARD_CLOSE = (1857, 462)                  # 贡献奖励窗右上 X


def _donate_left(e: Engine) -> int | None:
    for text, _, _ in e.ocr_boxes(DONATE_COUNT_ROI):
        m = re.search(r"(\d+)\s*/\s*(\d+)", text)
        if m and "捐" in text:
            return int(m.group(1))
    return None


def _donate(e: Engine, want: int) -> str:
    """金币档（初级，每次 5000 金币）捐到今天用了 want 次为止（每天共 5 次）。只有次数真的减了才算捐上。"""
    left = _donate_left(e)
    if left is None:
        raise StepFailed("读不出「捐献次数」")
    todo = max(0, want - (5 - left))
    if not todo:
        return f"今天已经捐够了（剩 {left}/5）"
    done = misses = 0
    while done < todo and misses < 3:
        if not tap_text(e, DONATE_GOLD_ROI, "捐献", "金币捐献 5000"):
            e.tap(*DONATE_GOLD_BTN, "金币捐献 5000（按坐标）")
        e.sleep(2.5)
        close_congrats(e)
        now = _donate_left(e)
        if now is not None and now < left:
            done, left, misses = done + (left - now), now, 0
            e.sleep(1)                       # 两次捐献间隔 ≥3 秒（游戏规则）
        else:
            misses += 1
    if done < todo:
        raise StepFailed(f"金币捐献只捐上 {done}/{todo} 次，点了次数不减")
    return f"金币捐献 {done} 次（剩 {left}/5）"


REWARD_OPEN_ROI = (800, 380, 1000, 300)     # 贡献奖励窗「公会今日贡献值」（大厅这块是公告，没有这几个字）


def _close_contribution(e: Engine) -> bool:
    """先关已领取的宝箱详情，再关贡献窗，看到大厅才返回。返回是否见过已领取提示。"""
    confirms = closes = 0
    for _ in range(8):
        frame = e.settled_frame()
        text = e.ocr_spots([(760, 395, 1040, 250), (30, 45, 420, 145)], frame)
        if "宝箱内容" in text and "奖励已领取" in text:
            # 12-31 节能档的确认按钮中心在 y=1100，旧坐标 1035 落在按钮上方。
            point = next(((x, y) for s, x, y in e.ocr_boxes((1100, 960, 356, 210), frame)
                          if s == "确认" and abs(x - 1280) < 70), None)
            if point and confirms < 3:
                e.tap(*point, "确认（已经领过）")
                confirms += 1
        elif "贡献奖励" in text and "今日贡献" in text:
            if closes >= 3:
                break
            e.tap(*REWARD_CLOSE, "关贡献奖励窗" + ("（再点）" if closes else ""))
            closes += 1
        elif "公会大厅" in e.ocr_text((30, 45, 420, 145), frame):
            return bool(confirms)
        e.sleep(1.5)
    raise StepFailed("关闭贡献奖励后未确认回到公会大厅")


def _contribution_reward(e: Engine) -> str:
    """贡献奖励：点今日贡献值够得着的最高档宝箱，前面的会一起领掉（实测 1950 点 1000 档一次领完 4 个）。"""
    if not _open_text(e, (300, 900, 420, 200), "贡献奖励", "贡献奖励", (700, 430, 1200, 300),
                      ["贡献值", "贡献奖励"], 15, REWARD_ENTRY):
        raise StepFailed("贡献奖励窗没打开")
    e.sleep(1)
    value = _first_int(e, REWARD_VALUE_ROI, fallback=-1)
    if value < 0:
        raise StepFailed("读不出公会今日贡献值")
    reachable = [t for t in REWARD_CHESTS if value >= t]
    if not reachable:
        _close_contribution(e)
        return f"没有够得着的宝箱（今日贡献值 {value}）"
    top = max(reachable)
    e.tap(REWARD_CHESTS[top], REWARD_CHEST_Y, f"领 {top} 档宝箱")
    e.sleep(2.5)
    got = close_congrats(e)
    already = _close_contribution(e)
    if not got and not already:
        raise StepFailed("未确认贡献宝箱领取结果")
    return f"贡献奖励已领（今日贡献值 {value}，点 {top} 档）" if got else f"贡献奖励今天已经领过（今日贡献值 {value}）"


MINE_TAB = {"个人": (1288, 288), "团队": (2047, 288)}
MINE_COUNT_ROI = (250, 1230, 420, 110)      # 左下「可执行个人数量 0/8」「可执行团队数量 1/6」
MINE_LIST = (1270, 340, 910, 1030)          # 团队列表里角色格子那一块（不含左边奖励、右边「挖矿」按钮）


def _mine_tab(e: Engine, name: str) -> None:
    roi = (1100 if name == "个人" else 1800, 230, 500, 130)
    if not _open_text(e, roi, "人" if name == "个人" else "团", f"{name}页签",
                      MINE_COUNT_ROI, [name], 5, MINE_TAB[name]):
        raise StepFailed(f"未确认切到{name}挖矿")


def _mine_left(e: Engine, kind: str) -> int | None:
    """只认指定行唯一可信的 n/m。标签和次数可能被分到两个重叠的框。"""
    boxes = e.ocr_boxes(MINE_COUNT_ROI)
    labels = [(x, y) for text, x, y in boxes if kind in text]
    if len(labels) != 1:
        return None
    lx, ly = labels[0]
    other = "个人" if kind == "团队" else "团队"
    counts = set()
    for text, x, y in boxes:
        # 两行中心相距约 45 像素。不要把「团队数量：8」和「8/8」拼成 88/8。
        if abs(y - ly) > 16:
            continue
        if other in text:
            return None
        if x < lx:
            continue
        for left, total in re.findall(r"(\d+)\s*[/／]\s*(\d+)", text):
            n, limit = int(left), int(total)
            if not limit or n > limit:
                return None
            counts.add((n, limit))
    return next(iter(counts))[0] if len(counts) == 1 else None


MINE_COLS = [1342 + 142 * k for k in range(6)]   # 团队一行最多 6 格，格子中心 x（实测 11-27）
MINE_VIEW_Y = (420, 1300)                          # 整格都在列表里的行才点（被上下边裁掉一半的不点）
MINE_TOAST_ROI = (850, 560, 1500, 200)             # 点「+」后约 1 秒的提示「自身可上阵的团队挖矿数量已达上限」


def green_plus_spots(frame) -> list[tuple[int, int]]:
    """团队列表里的绿色「+」空位（从上到下）。
    空位是约 137px 的绿色方框，框里一个会一闪一闪的绿十字（实测 11-27 05:07）；
    绿框头像里面是人脸、十字位置不绿，靠「十字比四角绿」区分。"""
    x0, y0, w, h = MINE_LIST
    roi = frame[y0:y0 + h, x0:x0 + w].astype(int)
    b, g, r = roi[..., 0], roi[..., 1], roi[..., 2]
    green = g - np.maximum(r, b)
    mask = ((g > 110) & (green > 15)).astype("uint8")
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    spots: list[tuple[int, int]] = []
    for x, y, bw, bh, _ in stats[1:]:
        if not (115 <= bw <= 160 and 115 <= bh <= 160):
            continue
        cx, cy = x + bw // 2, y + bh // 2
        if cx < 45 or cy < 45 or cx + 45 > w or cy + 45 > h:
            continue
        arm = np.r_[green[cy - 30:cy + 30, cx - 8:cx + 8].ravel(), green[cy - 8:cy + 8, cx - 30:cx + 30].ravel()].mean()
        corner = np.mean([green[cy + dy - 7:cy + dy + 7, cx + dx - 7:cx + dx + 7].mean()
                          for dx in (-35, 35) for dy in (-35, 35)])
        p = (x0 + cx, y0 + cy)
        if arm >= 10 and arm - corner >= 10 and not any(abs(p[0] - q[0]) < 40 and abs(p[1] - q[1]) < 40 for q in spots):
            spots.append(p)
    return sorted(spots, key=lambda p: (p[1], p[0]))


def mine_row_has_mine(frame, y: int) -> bool:
    """这一行有没有我的角色：上阵后格子上会盖一个约 58px 的黄色对勾（职业小图标也是黄的，但只有约 33px）。"""
    x0, _, w, _ = MINE_LIST
    band = frame[max(0, y - 75):y + 75, x0:x0 + w].astype(int)
    b, g, r = band[..., 0], band[..., 1], band[..., 2]
    mask = ((r > 200) & (g > 170) & (b < 110) & (r - b > 110)).astype("uint8")
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    return any(45 <= bw <= 80 and 45 <= bh <= 80 and area >= 400 for _, _, bw, bh, area in stats[1:])


def mine_row_grey_cells(frame, y: int, plus_xs: list[int]) -> int:
    """灰色头像＝空位但我没有合适的角色，我点不满它。
    灰格整体压暗，最亮处 ≤150；亮头像有白字「SSR」，最亮处 ≥247；没有格子的地方是饱和的棕底。"""
    hsv = cv2.cvtColor(frame[y - 45:y + 45], cv2.COLOR_BGR2HSV)
    n = 0
    for x in MINE_COLS:
        if any(abs(x - px) < 40 for px in plus_xs):
            continue
        cell = hsv[:, x - 45:x + 45]
        if np.percentile(cell[..., 2], 95) < 190 and cell[..., 1].mean() < 130:
            n += 1
    return n


def mine_rows(frames) -> list[dict]:
    """把一屏的「+」按行归组：y、各「+」的 x、有没有我的对勾、灰格数。
    「+」会闪，传两帧取并集，免得暗的那一下漏掉。"""
    rows: list[dict] = []
    for f in frames:
        for x, y in green_plus_spots(f):
            if not MINE_VIEW_Y[0] <= y <= MINE_VIEW_Y[1]:
                continue
            row = next((r for r in rows if abs(r["y"] - y) < 40), None)
            if row is None:
                rows.append({"y": y, "plus": [x]})
            elif not any(abs(x - px) < 40 for px in row["plus"]):
                row["plus"].append(x)
    last = frames[-1]
    for r in rows:
        r["plus"].sort()
        r["mine"] = mine_row_has_mine(last, r["y"])
        r["grey"] = mine_row_grey_cells(last, r["y"], r["plus"])
    return sorted(rows, key=lambda r: r["y"])


def _list_diff(a, b) -> float:
    x0, y0, w, h = MINE_LIST
    return float(cv2.absdiff(a[y0:y0 + h, x0:x0 + w], b[y0:y0 + h, x0:x0 + w]).mean())


def _still_list(e: Engine) -> list:
    """等列表停稳（滑动有惯性），返回最后两帧。"""
    prev = e.frame()
    for _ in range(10):
        e.sleep(0.4)
        cur = e.frame()
        if _list_diff(prev, cur) < 4:
            return [prev, cur]
        prev = cur
    return [prev, cur]


def _mine_swipe(e: Engine, up: bool) -> bool:
    """滑一下列表；返回 False 表示已经到头（画面没变）。"""
    before = _still_list(e)[-1]
    if up:
        e.dev.swipe(1700, 1250, 1700, 700)
    else:
        e.dev.swipe(1700, 700, 1700, 1250)
    after = _still_list(e)[-1]
    return _list_diff(before, after) >= 4


def _team_mining(e: Engine) -> str:
    """用户规则（2026-11-26）：05:00 刷新后每行点一个绿色「+」，点满「可执行团队数量」。
    实测（11-27）：点的那格若把一行凑满，这队马上开工，左下次数 -1，列表跳回顶部；
    没凑满只会在格子上盖黄色对勾（我已上阵，等别人凑满），次数不变。每行最多上 1 位。
    所以先从上往下找「只差我一格」的行（点了立刻开工），找完再给其余行各上一位。
    「可执行团队数量」把等人凑满的行也算进去：对勾行数到了剩余次数，再点会提示「…已达上限」（11-27 实测），
    看到这句就停。"""
    _mine_tab(e, "团队")
    left = _mine_left(e, "团队")
    if left is None:
        raise StepFailed("读不出「可执行团队数量」")
    if left == 0:
        return "团队挖矿今天已经上满了"
    started = pending = 0
    full = False
    for phase in ("凑满", "上阵"):
        if full:
            break
        if phase == "上阵":
            for _ in range(15):                  # 回到列表顶部
                if not _mine_swipe(e, up=False):
                    break
        scrolls = misses = 0
        skip: list[int] = []
        while left > 0 and scrolls < 15 and misses < 4:
            if phase == "上阵" and pending >= left:
                break
            rows = mine_rows(_still_list(e))
            e._save_frame("team_mine_list")
            cand = [r for r in rows if not r["mine"] and all(abs(r["y"] - y) >= 60 for y in skip)
                    and (phase == "上阵" or (len(r["plus"]) == 1 and not r["grey"]))]
            if not cand:
                if not _mine_swipe(e, up=True):
                    break                        # 到底了
                scrolls += 1
                skip = []
                continue
            row = cand[0]
            e.tap(row["plus"][0], row["y"], f"团队挖矿绿色加号（{phase}）")
            e.sleep(0.4)
            if "上限" in e.ocr_text(MINE_TOAST_ROI, frame=e.frame()):
                e.log("游戏提示：自身可上阵的团队挖矿数量已达上限")
                full = True
                break
            e.sleep(2)
            e._save_frame("team_mine_tap")
            now = _mine_left(e, "团队")
            if now is not None and now < left:
                started += left - now
                left, misses, scrolls, skip = now, 0, 0, []   # 开工了，列表跳回顶部
                continue
            skip.append(row["y"])
            if mine_row_has_mine(_still_list(e)[-1], row["y"]):
                pending += 1
                misses = 0
            else:
                misses += 1
    msg = f"团队挖矿：凑满开工 {started} 队，另上阵 {pending} 行等人凑满"
    if left == 0 or full:
        return msg + "，已经上满了"
    return msg + f"，可执行团队数量还剩 {left}（没找到更多能点的空位）"


def _personal_mining(e: Engine) -> str:
    _mine_tab(e, "个人")
    left = _mine_left(e, "个人")
    if left == 0:
        return "个人挖矿今天已经上满了（可执行个人数量 0）"
    if left is None:
        raise StepFailed("读不出可执行个人数量")
    for attempt in range(3):
        # 节能档有时把「一」和「键挖矿」分成两块（2026-12-25 荣耀平板）
        if not tap_text(e, (1400, 1400, 700, 160), "键挖矿", "一键挖矿"):
            raise StepFailed("还有可执行个人数量，但没找到一键挖矿按钮")
        # 数量有时延迟十几秒才刷新；读数不确定时绝不补点。
        e.sleep(4)
        for tick in range(7):
            if tick:
                e.sleep(2)
            now = _mine_left(e, "个人")
            if now is not None and now < left:
                return f"公会个人挖矿已上阵（可执行个人数量 {left} → {now}）"
        if now != left:
            raise StepFailed("挖矿后无法确认可执行个人数量")
    raise StepFailed(f"点了一键挖矿，可执行个人数量没变（{left}）")


def guild(e: Engine) -> None:
    """早上那次（05:05）：公会签到（对角线上靠中心的空格）、捐献、团队挖矿抢位、个人一键挖矿。"""
    with e.step("enter"):
        _guild_enter(e, keep_signin=e.wants("signin"))

    # 配置栏没勾的步跳过；后面的步按现在停在哪（公会主页 / 大厅 / 挖矿页）自己走过去
    in_hall = mining = False
    if e.wants("signin"):
        with e.step("signin"):
            msg = _guild_signin(e)
            e.note(msg, skipped=msg.startswith("今天已经签过") and "没有可领" in msg)
            _guild_hall(e)
        in_hall = True

    if e.wants("donate"):
        with e.step("donate"):
            if not in_hall:
                _guild_hall(e)
            in_hall = True
            msg = _donate(e, int(e.option("guild_donate", 0) or 0))
            e.note(msg, skipped=msg.startswith("今天"))

    if e.wants("team"):
        with e.step("team"):
            _guild_mining(e, from_hall=in_hall)
            mining = True
            msg = _team_mining(e)
            e.note(msg, skipped="今天已经上满" in msg)

    if e.wants("mine"):
        with e.step("mine"):
            if not mining:
                _guild_mining(e, from_hall=in_hall)
            msg = _personal_mining(e)
            e.note(msg, skipped="不在" in msg or "上满" in msg)

    with e.step("back"):
        go_home(e)


def _mine_claim_button(e: Engine, frame) -> tuple[int, int] | None:
    # 个人、团队两页都有「可执行个人数量」；还要确认个人标签是高亮的。
    if frame[265:308, 1050:1170].mean() < 160 or "个人" not in e.ocr_text(MINE_COUNT_ROI, frame):
        raise StepFailed("未确认个人挖矿页，不点领取")
    # 旧界面底部绿色按钮，不能把灰色「一键领取」或相邻的「一键挖矿」当作可领。
    b, g, r = frame[1430:1460, 2305:2337].mean(axis=(0, 1))
    if g > 205 and g - max(b, r) > 35 and "键领取" in e.ocr_text((1970, 1380, 440, 155), frame):
        return 2185, 1446
    rows = e.ocr_boxes((2100, 350, 345, 1010), frame)
    for text, x, y in rows:
        if (text == "领取" and 2220 <= x <= 2330 and 414 < y < 1316
                and _bright_button(frame, x, y)
                and any("已完成" in s and 76 <= y - cy <= 142 for s, _, cy in rows)):
            return x, y
    # 还有明显的黄色按钮却没读到文字时不能报「没有可领」。
    strip = frame[423:1320, 2170:2220]
    if (np.min(strip[:, :, 1:], axis=2) > 215).mean() > .045:
        raise StepFailed("个人挖矿右侧按钮读不清，未点击")
    return None


def _claim_mining(e: Engine) -> bool:
    point = _mine_claim_button(e, e.settled_frame())
    if not point:
        return False
    e.tap(*point, "领取个人挖矿全部奖励")
    # 12-25 实测公会币先增加，数秒后才出奖励窗。不要连点下一行。
    closes = 0
    for _ in range(12):
        e.sleep(2 if closes else 1.4)
        frame = e.settled_frame()
        text = e.ocr_spots([(790, 75, 1000, 176), (880, 1420, 800, 120)], frame)
        if "Congratulations" in text or "请点击任一处" in text:
            if closes >= 3:
                raise StepFailed("挖矿奖励窗仍未关闭，不重复领取")
            e.sleep(.7)
            e.tap(1280, 1478, "关闭挖矿奖励")
            closes += 1
        elif closes:
            if _mine_claim_button(e, frame):
                raise StepFailed("领完后仍有可领的个人挖矿奖励")
            return True
    raise StepFailed("未确认挖矿奖励弹窗，不重复领取")


def guild_reward(e: Engine) -> None:
    """晚上那次（22:30）：领签到板的连线奖励（早上没签成的这时补签）、贡献奖励宝箱（要等会员捐够）、挖矿一键领取（挖完 2 小时后才有）。"""
    with e.step("enter"):
        _guild_enter(e, keep_signin=e.wants("signin"))

    if e.wants("signin"):
        with e.step("signin"):
            msg = _guild_signin(e)
            e.note(msg, skipped=msg.startswith("今天已经签过") and "没有可领" in msg)

    in_hall = False
    if e.wants("reward"):
        with e.step("reward"):
            _guild_hall(e)
            in_hall = True
            msg = _contribution_reward(e)
            e.note(msg, skipped=msg.startswith("没有"))

    if e.wants("claim"):
        with e.step("claim"):
            _guild_mining(e, from_hall=in_hall)
            _mine_tab(e, "个人")
            if _claim_mining(e):
                e.note("个人挖矿奖励已全部领取")
            else:
                e.note("个人挖矿没有可领的奖励", skipped=True)

    with e.step("back"):
        go_home(e)


def _first_int(e: Engine, roi: tuple[int, int, int, int], fallback: int = 0) -> int:
    nums = e.ocr_ints(roi)
    return nums[0] if nums else fallback


def _arena_targets(e: Engine) -> list[str]:
    raw = str(e.option("arena_targets", "") or "")
    parts = [p.strip() for p in raw.replace("，", ",").replace("、", ",").replace("\n", ",").split(",")]
    parts = [p for p in parts if p]
    return parts            # 没填＝不打（2026-12-09 开源准备：默认值不带任何玩家的 ID）


ARENA_POINTS_ROI = (560, 300, 300, 70)     # 竞技场列表页左上「积分 9029」的数字
ARENA_REWARD_ICON = (841, 1398)            # 左下「每日奖励」宝箱图标（文字标签有时点不开）


def _arena_points(e: Engine) -> int | None:
    nums = [n for n in e.ocr_ints(ARENA_POINTS_ROI) if n >= 100]
    return nums[0] if nums else None


ARENA_SETTLE_ROI = (1650, 640, 600, 150)    # 竞技页「竞技场」卡片上的「排名结算中 / 开启倒数」


# 樱境 2026-12-01 实测结算页：「获得积分 +45」在 (1107,1432)、「Battle Win」在 y≈180。以前框的位置都偏了，
# 一直认不出，只是靠先死等 42 秒碰巧够用。
ARENA_RESULT_ROI = (800, 1360, 900, 150)   # 结算页底部「获得积分 +n」
ARENA_BANNER_ROI = (700, 60, 1200, 260)    # 结算页顶部「Battle Win / Lose」
ARENA_START_ROI = (2050, 1330, 500, 140)   # 竞技场组队页右下黄按钮「战斗开始」
ARENA_FIGHT_LIMIT_S = 150                  # 一场竞技场最多等多久出结算页
ARENA_LEFT_ROI = (700, 1420, 900, 120)      # 竞技场列表页底部「今日可挑战次数 5/5」


def _open_arena_list(e: Engine) -> None:
    e.tap(1332, 652, "竞技场")
    e.sleep(4)
    _wait_arena_list(e, entering=True)


def _wait_arena_list(e: Engine, timeout: float = 40, entering: bool = False) -> None:
    """樱境 2026-12-01 03:04：点进竞技场后粉色加载动画转了好几秒，次数读不到被当成 0，记了「今天没有次数」一场没打。
    等加载完、左上积分读得出来才算进了列表页。"""
    end = time.monotonic() + timeout
    retry_at = end - timeout + 10
    retries = 0
    while True:
        frame = e.settled_frame()
        if _arena_points(e) is not None:
            return
        if time.monotonic() > end:
            raise StepFailed(f"点了竞技场，{timeout:.0f} 秒还没进到列表页（读不到积分）")
        if entering and retries < 2 and time.monotonic() >= retry_at:
            if _glory_season(e, frame) and "结算中" not in e.ocr_text(ARENA_SETTLE_ROI, frame):
                e.tap(1332, 652, "竞技场（再点）")
            retries += 1
            retry_at = time.monotonic() + 10
        e.sleep(1.5)


def _arena_left(e: Engine) -> int:
    for _ in range(3):
        e.settled_frame()
        nums = e.ocr_ints(ARENA_LEFT_ROI)
        if nums:
            return nums[0]
        e.sleep(1.5)
    raise StepFailed("读不出竞技场今日可挑战次数")


ARENA_LIST_ROI = (300, 480, 2260, 700)      # 竞技场名单（可见约 4 行）
# 樱境 2026-12-03 手机虚拟屏实测：「今日可挑战次数 0/5」右边黄色 + → 「购买挑战次数」窗（本日可购买次数 20/20）
ARENA_PLUS = (1714, 1444)
ARENA_BUY_OK = (1570, 1064)
ARENA_BUY_CANCEL = (974, 1064)


def _arena_target_on_screen(e: Engine, targets: list[str]) -> tuple[int, int] | None:
    """当前这屏名单里，第一个是目标 ID、且同一行有「挑战」按钮的那行的按钮位置。
    樱境 2026-12-01 03:20：按名字高度点固定 x 会点开玩家资料页，所以只点同一行的「挑战」按钮。"""
    boxes = e.ocr_boxes(ARENA_LIST_ROI)
    buttons = [(x, y) for text, x, y in boxes if "挑战" in text and x > 2000]
    for text, _cx, cy in boxes:
        if any(t in text for t in targets):
            hit = next(((x, y) for x, y in buttons if abs(y - cy) < 90), None)
            if hit:
                return hit
    return None


def _scan_arena_targets(e: Engine, targets: list[str], pages: int = 12) -> tuple[int, int] | None:
    """名单滑到顶，从上往下一屏屏找，返回排名最高的目标的「挑战」按钮。"""
    for _ in range(4):
        e.dev.swipe(1700, 700, 1700, 1150, 400)
        e.sleep(0.8)
    last = None
    for _ in range(pages):
        e.settled_frame()
        hit = _arena_target_on_screen(e, targets)
        if hit:
            return hit
        names = tuple(t for t, _x, _y in e.ocr_boxes(ARENA_LIST_ROI))
        if names == last:          # 翻不动了：到底
            return None
        last = names
        e.dev.swipe(1700, 1100, 1700, 760, 900)     # 慢滑约两行，不甩
        e.sleep(1.0)
    return None


def _arena_daily_left(e: Engine) -> int:
    """只有明确读到 5/5 才能确定今天还没打。只读出分母 5 不算。"""
    for _ in range(3):
        text = e.ocr_text((1370, 1390, 300, 110))
        if m := re.search(r"(?<!\d)([0-5])\s*/\s*5(?!\d)", text):
            return int(m[1])
        e.sleep(1)
    raise StepFailed("未能核实竞技场次数，今天是否已经挑战过不确定")


def _arena_random_button(e: Engine) -> tuple[int, int]:
    frame = e.settled_frame()
    buttons = [(x, y) for text, x, y in e.ocr_boxes((2100, 510, 430, 730), frame)
               if text.strip() == "挑战" and 2210 <= x <= 2410 and 565 <= y <= 1190
               and _bright_button(frame, x, y)]
    if not buttons:
        raise StepFailed("没有找到可点击的竞技场「挑战」按钮")
    return random.choice(buttons)


def arena(e: Engine) -> None:
    once = e.option("arena_daily_once", False)
    if once and (not e.wants("fights") or e.done_today("arena_daily_once")):
        for step in ("enter", "fights", "reward", "back"):
            if e.wants(step):
                with e.step(step):
                    e.note("随机模式不领竞技场奖励" if step == "reward" else "今天不再随机挑战", skipped=True)
        return
    with e.step("enter"):
        open_from_home(e, GLORY_ARENA, "竞技", "竞技", title_roi=(40, 40, 400, 170))
        # 樱境 2026-11-30（周一）05:03：竞技场卡片显示「排名结算中 开启倒数 00:26:06」，次数读成 0/5，
        # 以前当成「今天没有次数」记了完成，实际一场没打。结算中就算失败，留给续接 / 下一次登录。
        if has_text(e, ARENA_SETTLE_ROI, "结算中"):
            m = re.search(r"\d+:\d+:\d+", e.ocr_text(ARENA_SETTLE_ROI))
            raise StepFailed(f"竞技场排名结算中，还没开放{f'（开启倒数 {m.group(0)}）' if m else ''}")
        _open_arena_list(e)

    if e.wants("fights"):
        _arena_fights(e, once=once)
    if e.wants("reward"):
        if once:
            with e.step("reward"):
                e.note("随机模式不领竞技场奖励，请在每日任务领奖", skipped=True)
        else:
            _arena_reward(e)

    with e.step("back"):
        go_home(e)


def _arena_fights(e: Engine, once: bool = False) -> None:
    with e.step("fights"):
        targets = [] if once else _arena_targets(e)
        if not once and not targets:
            e.note("未填竞技场目标。可填玩家名字或开启「每天随机挑战一次」", skipped=True)
            return
        want = 0 if once else max(0, int(e.option("arena_buy", 0) or 0))
        wins = losses = bought = 0
        tried_buy = False
        for _ in range(1 if once else 5 + want + 2):
            left = _arena_daily_left(e) if once else _arena_left(e)
            if once and left != 5:
                e.note(f"竞技场剩 {left}/5，今天已挑战过，不再打", skipped=True)
                return
            if left <= 0:
                if not want or tried_buy:
                    break
                # 樱境 2026-12-03：免费 5 次打完，按选项买次数（弹窗和荣耀之巅一样，看「本日可购买次数」，重跑不多买）
                tried_buy = True
                bought = _buy_tries(e, ARENA_PLUS, ARENA_BUY_OK, ARENA_BUY_CANCEL, want)
                if not bought:
                    break
                _wait_arena_list(e)
                continue
            hit = _arena_random_button(e) if once else _scan_arena_targets(e, targets)
            if not hit:
                # 樱境 2026-12-01 08:17：目标排第 9，只看了滑到顶后的前 4 名，记成「今天没有挑战次数」，一场没打。
                # 现在整张名单往下翻着找；真找不到就算失败（黄格），别再当成完成。
                raise StepFailed(f"名单里找不到目标 ID（{'、'.join(targets)}），还剩 {left} 次没打"
                                 + (f"；已打 {wins + losses} 场" if wins or losses else ""))
            before = _arena_points(e)
            e.tap(*hit, "随机挑战" if once else "挑战目标")
            e.sleep(4)
            if close_profile(e):
                raise StepFailed("点「挑战」打开了玩家资料页，没进对战准备")
            if once:
                if not has_text(e, ARENA_START_ROI, "战斗开始"):
                    raise StepFailed("未能确认竞技场组队页，没有开始战斗")
                # 先写入当天的防重记录，防止断线或续接再次开打。
                e.mark_today("arena_daily_once")
            e.tap(2353, 1422, "战斗开始")
            # 用户 2026-12-01：以前死等 42 秒再看，太久；改成开打后每秒看一次结算页，一出来就点
            fight_t0 = time.monotonic()
            recheck = [] if once else [6, 12, 18]   # 只打一场时不重发开始指令
            # 随机对手可能打得更久。实测一场已接近原来的 150 秒。
            limit = 360 if once else ARENA_FIGHT_LIMIT_S
            while time.monotonic() - fight_t0 < limit:
                e.sleep(1)
                if has_text(e, ARENA_RESULT_ROI, "获得积分"):
                    break
                # 樱境 2026-12-13 08:23：「战斗开始」那一下游戏没认，停在组队页干等 150 秒；按钮还在就再点（同试炼）
                if recheck and time.monotonic() - fight_t0 > recheck[0]:
                    recheck.pop(0)
                    if has_text(e, ARENA_START_ROI, "战斗开始"):
                        e.tap(2353, 1422, "战斗开始（再点）")
            else:
                raise StepFailed(f"竞技场战斗 {limit} 秒还没看到结算页")
            e.log(f"战斗 {time.monotonic() - fight_t0:.0f} 秒出结算")
            e._save_frame(f"arena_result_{wins + losses + 1}")
            banner_win = has_text(e, ARENA_BANNER_ROI, "Win") or has_text(e, ARENA_BANNER_ROI, "胜利")
            e.tap(2463, 1438, "退出结算")
            e.sleep(2)
            for _ in range(3):              # 2026-12-09 22:11：这一下游戏没认，停在 Battle Win 上干等 40 秒记失败
                if not has_text(e, ARENA_RESULT_ROI, "获得积分"):
                    break
                e.tap(2463, 1438, "退出结算（再点）")
                e.sleep(3)
            _wait_arena_list(e)             # 网络慢时退出结算后列表要转一会儿，读早了积分和次数都读不到
            # 樱境 2026-11-28：结算页的「Win」从来没认出来过（4 天都记成 0 胜 5 负，实际积分涨了），
            # 改成看列表页积分涨跌：赢了涨、输了跌（约 -20）。积分读不到才退回去看结算页文字。
            after = _arena_points(e)
            won = (after > before) if before is not None and after is not None else banner_win
            wins += 1 if won else 0
            losses += 0 if won else 1
            if before is not None and after is not None:
                e.log(f"第 {wins + losses} 场{'胜' if won else '负'}：积分 {before} → {after}")
        msg = (f"竞技场打了 {wins + losses} 场：胜 {wins} 负 {losses}" if wins or losses
               else "竞技场今天没有挑战次数")
        if bought:
            msg += f"（其中买了 {bought} 次）"
        e.note(msg, skipped=not (wins or losses))


def _arena_reward(e: Engine) -> None:
    with e.step("reward"):
        # 樱境 2026-11-28：点文字标签有时窗口没开（宝箱上明明有红点却记成「没有可领的」），
        # 改成点宝箱图标，等窗口里「今日胜场」出来再找「一键领取」。
        opened = False
        for attempt in range(3):
            if attempt and _arena_points(e) is None:
                break
            e.tap(*ARENA_REWARD_ICON, "每日奖励")
            for _ in range(4):
                e.sleep(2)
                if has_text(e, (300, 150, 2000, 400), "胜场"):
                    opened = True
                    break
            if opened:
                break
        if not opened:
            e._save_frame("arena_reward_not_opened")
            e.note("每日奖励窗口没打开（截图存了 arena_reward_not_opened）", skipped=True)
        elif tap_text(e, (1700, 1350, 700, 180), "一键领取", "领每日奖励"):
            e.sleep(3)
            close_congrats(e)
            e.note("竞技场每日奖励已领")
        else:
            # 樱境 2026-12-11：窗里没有「一键领取」了，「今日胜场」「今日连胜」两页每行各一个黄色「领取」（08:10 打了 5 场 5 胜，
            # 两页 10 个都亮着，程序却记「没有可领的」，竞技币一点没涨）。两页都逐行点到没有「领取」为止。
            got = sum(_arena_reward_rows(e, tab) for tab in ARENA_REWARD_TABS)
            if got:
                e.note(f"竞技场每日奖励领了 {got} 档")
            else:
                e._save_frame("arena_reward_nothing")
                e.note("没有可领的竞技场每日奖励", skipped=True)
        if opened and _arena_points(e) is None:      # 奖励窗是整页的，退回列表页，后面当场截竞技币才截得到
            e.dev.back()
            e.sleep(2)


ARENA_REWARD_TABS = {"胜场": (590, 268), "连胜": (1145, 268)}   # 每日奖励窗顶上两页「今日胜场:5」「今日连胜:4」
ARENA_REWARD_COL = (1780, 330, 440, 1050)                     # 每行右边的「领取」按钮那一列（右上角红色礼物角标会读成「6」）


def _bright_button(frame, x: int, y: int) -> bool:
    """「领取」按钮亮黄＝能领；暗橄榄色＝还没达成（同样写着「领取」，点了没反应）。看字左边一块按钮底色的亮度（2026-12-11 实测 254 / 158）。"""
    patch = cv2.cvtColor(frame[max(0, y - 25):y + 25, max(0, x - 150):max(1, x - 60)], cv2.COLOR_BGR2HSV)
    return patch.size > 0 and float(np.median(patch[..., 2])) > 215


def _arena_reward_buttons(e: Engine) -> list[tuple[int, int]]:
    frame = e.settled_frame()
    return [(x, y) for text, x, y in e.ocr_boxes(ARENA_REWARD_COL, frame) if text.strip() == "领取" and _bright_button(frame, x, y)]


def _arena_reward_rows(e: Engine, tab: str) -> int:
    """切到每日奖励窗的一页，逐个点「领取」（领完的变灰 / 排到后面），点到这一页没有为止；再往上滑一屏看第 6 行以后。返回领了几档。"""
    e.tap(*ARENA_REWARD_TABS[tab], f"每日奖励「今日{tab}」页")
    e.sleep(1.5)
    got = 0
    for _ in range(2):
        for _ in range(12):
            btns = _arena_reward_buttons(e)
            if not btns:
                break
            e.tap(*btns[0], f"领「今日{tab}」奖励")
            e.sleep(2)
            close_congrats(e)
            got += 1
        e.dev.swipe(1300, 1150, 1300, 450, 500)
        e.sleep(1.5)
        if not _arena_reward_buttons(e):
            break
    return got


CHEST_X = {1: 1073, 3: 1304, 5: 1546, 7: 1781, 9: 2016}
CHEST_Y = 242


def _close_reward(e: Engine) -> bool:
    """关掉「Congratulations / 请点击任一处」大奖励窗；没有就返回 False。"""
    for _ in range(3):
        if has_text(e, (300, 60, 2000, 220), "Congratulations") or \
           has_text(e, (300, 1400, 2000, 200), "请点击任一处"):
            e.tap(1280, 400, "关奖励窗")
            e.sleep(2)
        else:
            return True
    return False


TASK_CLAIM_ROI = (2050, 280, 480, 1150)      # 任务页右侧那一列按钮（领取 / 前往）


def _task_claim_buttons(e: Engine) -> list[tuple[int, int]]:
    """能领的「领取」（亮黄）。暗橄榄色的是还没达成（樱境 2026-12-10/11：每周「累积登入5天 4/5」，每晚白点 3 下、多等 30 秒，还记成「任务已领」）。"""
    frame = e.settled_frame()
    return [(x, y) for text, x, y in e.ocr_boxes(TASK_CLAIM_ROI, frame) if "领取" in text and _bright_button(frame, x, y)]


def _claim_task_column(e: Engine, label: str) -> bool:
    """右侧那一列「领取」：点任意一个就把能领的一次领完。

    2026-12-06 22:50：第一下游戏没收，页面上「领取」还都在、进度 0/9，旧代码点一次就当领完了，
    接着读到进度 0 宝箱一个没点。现在点完还看得到「领取」就再点，最多 3 次。"""
    tapped = False
    for n in range(3):
        btns = _task_claim_buttons(e)
        if not btns:
            return tapped
        e.tap(*btns[0], f"{label}·领取" + ("（再点）" if n else ""))
        tapped = True
        e.sleep(3)
        _close_reward(e)
        e.sleep(1)
    if _task_claim_buttons(e):
        e._save_frame(f"tasks_{label}_claim_stuck")
        e.log(f"{label}：点了 3 次「领取」还在（截图存了 tasks_{label}_claim_stuck）", "warn")
    return tapped


def _chest_badge(frame, x: int) -> bool:
    """右上礼物角标中心在 y≈175–207。8/9 反馈图压缩后偏浅，按红色分量差识别，避开箱盖。"""
    box = frame[135:222, x + 30:x + 67]
    if not box.size:
        return False
    b, g, r = cv2.split(box.astype(np.int16))
    orange = (r > 160) & (r - g > 45) & (r - b > 55) & (g < 190) & (b < 170)
    return np.count_nonzero(orange) >= 150  # 反馈图及实机图有角标 325–677，无角标最多 44


def _task_chests(e: Engine, expected: int | None = None) -> tuple[int, list[int]]:
    """同一帧看进度和五档角标。领宝箱不改变进度，关窗后要等原任务栏重新出现。"""
    for attempt in range(3):
        if attempt:
            e.sleep(1)
        frame = e.settled_frame()
        raw = getattr(e, "ocr_upright", e.ocr_text)((690, 275, 300, 90), frame)
        nums = [int(n) for n in re.findall(r"\d+", raw)]
        if nums and (expected is None or nums[0] == expected):
            return nums[0], [t for t, x in CHEST_X.items() if t <= nums[0] and _chest_badge(frame, x)]
        if not nums and attempt == 0:
            _close_reward(e)  # 12-10：任务奖励窗迟到，遮住了进度
    raise StepFailed("未能确认任务进度，无法判断宝箱状态")


def _claim_chests(e: Engine, label: str) -> str:
    """每日先点最左边可领的一档，每周仍从最高档开始。一次领掉多档时跳过已消失的角标。"""
    progress, pending = _task_chests(e)
    if not progress:
        return "任务进度为 0，没有宝箱可领"
    claimed = False
    tapped = set()
    while pending:
        t = pending[-1] if label == "每周" else pending[0]
        if t in tapped:
            raise StepFailed(f"{label}：{t} 点宝箱仍有领取标记")
        tapped.add(t)
        e.tap(CHEST_X[t], CHEST_Y, f"领 {t} 点宝箱")
        e.sleep(3)
        if has_text(e, (500, 380, 900, 220), "此宝箱已领"):
            e.tap(1280, 1035, "确认（这个宝箱已经领过）")
            e.sleep(1.5)
        elif _close_reward(e):
            claimed = True
        else:
            raise StepFailed(f"{label}：{t} 点宝箱奖励窗未关闭")
        _, pending = _task_chests(e, progress)
    return "宝箱已领" if claimed else "没有可领的宝箱"


def _open_tasks(e: Engine) -> None:
    open_from_home(e, (1330, 1470), "任务", "任务", title_roi=(20, 20, 460, 170))


def tasks(e: Engine) -> None:
    # 两项升级与领奖分别勾选。只检查各自的 0/1，不看总点数，也不提前领奖。
    if e.wants("equip"):
        with e.step("equip"):
            _run_daily_upgrade(e, "daily_equip_once", "装备强化1次", _daily_equip)
    if e.wants("hero"):
        with e.step("hero"):
            _run_daily_upgrade(e, "daily_hero_once", "英雄等级提升1次", _daily_hero)

    opened = e.wants("daily")
    if opened:
        _tasks_daily(e)

    if e.wants("guild"):
        with e.step("guild"):
            if not opened:
                _open_tasks(e)
            opened = True
            e.tap(302, 803, "公會页签")
            e.sleep(3.5)
            if _claim_task_column(e, "公會"):
                e.note("公會：已领完")
            else:
                e.note("公會：没有可领的任务", skipped=True)

    if e.wants("weekly"):
        with e.step("weekly"):
            if not opened:
                _open_tasks(e)
            e.tap(302, 470, "每周页签")
            e.sleep(3.5)
            claimed = _claim_task_column(e, "每周")
            chest = _claim_chests(e, "每周")
            if claimed or "宝箱已领" in chest:
                e.note(f"每周：{'任务已领' if claimed else '任务不用领'}；{chest}")
            else:
                e.note("每周：没有红点 / 没有可领的", skipped=True)

    with e.step("back"):
        go_home(e)


def _daily_row(e: Engine, frame, quest: str) -> tuple[bool, tuple[int, int] | None]:
    """返回本项是否已经完成，以及尚未完成时同行的「前往」坐标。"""
    # 三个条件须在同一行。尤其不能把「英雄技能等级提升」或市集的前往当成升级。
    rows = e.ocr_boxes((565, 445, 705, 965), frame)
    for text, _, y in rows:
        if text.replace(" ", "") != quest or not 510 <= y <= 1310:
            continue
        # 大框有时漏掉小数字，只在缺读时复核该行，已有的 1/1 不能被复读覆盖。
        counts = [s.replace(" ", "") for s, x, cy in rows if abs(x - 1030) < 60 and abs(cy - y - 69) < 32]
        if not counts:
            counts = [s.replace(" ", "") for s, _, _ in e.ocr_boxes((930, y + 11, 200, 113), frame)]
        if counts == ["1/1"]:
            return True, None
        if counts != ["0/1"]:
            continue
        hit = next(((x, cy) for s, x, cy in e.ocr_boxes(TASK_CLAIM_ROI, frame)
                    if s.strip() == "前往" and abs(cy - y) < 44 and abs(x - 2270) < 80), None)
        return False, hit
    return False, None


def _find_daily_row(e: Engine, quest: str) -> tuple[bool, tuple[int, int] | None]:
    for page in range(6):
        frame = e.settled_frame()
        if "每日" not in e.ocr_text((44, 285, 503, 146), frame):
            break
        done, hit = _daily_row(e, frame, quest)
        if done or hit:
            return done, hit
        if page < 5:
            e.dev.swipe(1390, 1230, 1390, 678, 950)
            e.sleep(1.4)
    return False, None


def _gear_candidates(e: Engine, frame) -> list[tuple[int, int]]:
    """只匹配右侧背包内的白底 1 级角标，不点左侧穿戴栏和底部的分解 / 一键装备。"""
    if "一键卸下" not in e.ocr_text((1860, 1215, 385, 173), frame):
        return []
    tpl = e.templates["gear_lv1"][0]
    scores = cv2.matchTemplate(frame[240:1230, 1550:2550], tpl, cv2.TM_CCOEFF_NORMED)
    ys, xs = np.where((scores >= .91) & (scores == cv2.dilate(scores, np.ones((25, 25), np.uint8))))
    # 角标在格子左下，点击其右上方的格子中心。
    return [(int(x) + 1620, int(y) + 203) for y, x in zip(ys, xs)
            if y >= 110 and min(abs(int(x) - col) for col in (42, 240, 439, 637, 835)) < 24]


def _gear_selected(e: Engine, frame) -> bool:
    if not e.see("gear_lv1", frame):
        return False
    actions = e.ocr_text((920, 450, 580, 148), frame)
    return ("穿戴" in actions and "锁定" in actions and "解锁" not in actions
            and "强化" in e.ocr_text((1160, 1230, 345, 140), frame))


def _gear_minimum(frame) -> bool:
    # 「-10」由明黄变灰，数字 1 在部分画面上会被 OCR 读作 T。
    return float(np.median(frame[1300:1352, 180:310, 2])) < 165


GEAR_MATERIALS = (1050, 209, 420, 110)
GEAR_PREVIEW = (533, 433, 480, 99)


def _gear_ready(e: Engine, frame) -> bool:
    if not _gear_minimum(frame) or "强化消耗素材" not in e.ocr_text(GEAR_MATERIALS, frame):
        return False
    if re.findall(r"\+(\d+)", e.ocr_text(GEAR_PREVIEW, frame)) != ["1", "2"]:
        return False
    material = re.fullmatch(r"(\d+)/20", e.ocr_text((1070, 418, 432, 125), frame).replace(",", ""))
    return bool(material and int(material[1]) >= 20
                and e.ocr_ints((1140, 1280, 174, 104), frame) == [7]
                and "强化" in e.ocr_text((1100, 1260, 390, 135), frame))


def _daily_equip(e: Engine) -> bool:
    for page in range(4):
        frame = e.settled_frame()
        candidates = _gear_candidates(e, frame)
        if candidates:
            break
        if page == 3 or "拥有数" not in e.ocr_text((1550, 134, 900, 115), frame):
            return False
        e.dev.swipe(1900, 1110, 1900, 400, 750)
        e.sleep(1.5)
    e.tap(*random.choice(candidates), "随机查看 1 级装备")
    e.sleep(1.6)
    if not _gear_selected(e, e.settled_frame()):
        return False
    e.tap(1354, 1310, "打开装备强化")
    e.sleep(1.6)
    # 实测默认把 +1 直接升到 +50，先减到最少，再核对等级和两种花费。
    for _ in range(6):
        frame = e.settled_frame()
        if "强化消耗素材" not in e.ocr_text(GEAR_MATERIALS, frame):
            return False
        if _gear_minimum(frame):
            break
        e.tap(247, 1324, "强化数量减 10")
        e.sleep(.65)
    if not _gear_ready(e, e.settled_frame()):
        return False
    e.mark_today("daily_equip_once")
    e.tap(1371, 1326, "装备强化 +1 → +2（7 金币、20 素材）")
    e.sleep(3)
    return True


def _hero_candidates(e: Engine, frame) -> list[tuple[int, int, int]]:
    # 从头像左下角等级移到头像中央。只滚动列表，不改玩家的筛选和排序。
    return sorted((int(s), x + 50, y - 62)
                  for s, x, y in e.ocr_boxes((0, 291, 398, 1100), frame)
                  if re.fullmatch(r"[1-9]|10", s) and min(abs(x - 52), abs(x - 232)) < 28
                  and 451 <= y <= 1350)


def _hero_ready(e: Engine, frame, level: int) -> bool:
    lv = re.search(r"Lv\.?\s*(\d+)\s*/\s*(\d+)", e.ocr_text((2250, 244, 243, 118), frame), re.I)
    if not lv or int(lv[1]) != level or not 1 <= level < int(lv[2]):
        return False
    exp = re.search(r"(\d+)\s*/\s*(\d+)", e.ocr_text((1900, 309, 402, 94), frame))
    if not exp or not 0 < int(exp[2]) - int(exp[1]) <= 2600:
        return False
    # 先核对低档经验书的存量，一键升级和直接点经验书都不用。
    books = e.ocr_boxes((1610, 404, 870, 248), frame)
    have = sum(value * int(s[1:]) for s, x, y in books if re.fullmatch(r"[xX]\d+", s) and abs(y - 578) < 22
               for cx, value in ((1692, 30), (1872, 140), (2052, 540), (2232, 1100), (2412, 2600))
               if abs(x - cx) < 60)
    return (have >= int(exp[2]) - int(exp[1])
            and any(s == "升级" and abs(x - 1842) < 60 and abs(y - 1274) < 35
                    for s, x, y in e.ocr_boxes((1620, 1180, 439, 187), frame)))


def _daily_hero(e: Engine) -> bool:
    for page in range(10):
        frame = e.settled_frame()
        if "经验书" not in e.ocr_text((1573, 371, 615, 90), frame):
            return False
        for level, x, y in _hero_candidates(e, frame)[:3]:
            e.tap(x, y, f"查看 {level} 级英雄")
            e.sleep(1.5)
            current = e.settled_frame()
            if "经验书" not in e.ocr_text((1573, 371, 615, 90), current):
                return False
            if _hero_ready(e, current, level):
                e.mark_today("daily_hero_once")
                e.tap(1840, 1270, "英雄普通升级一次")
                e.sleep(3)
                return True
        if page < 9:
            e.dev.swipe(280, 1280, 280, 368, 170)
            e.sleep(2)
    return False


def _run_daily_upgrade(e: Engine, key: str, quest: str, action) -> None:
    if e.done_today(key):
        e.note("今天已尝试，不重复消耗", skipped=True)
        return
    _open_tasks(e)
    done, hit = _find_daily_row(e, quest)
    if done:
        e.note("今天已完成", skipped=True)
    elif not hit:
        e.note("未确认本项为 0/1 或未找到前往按钮", skipped=True)
    else:
        e.tap(*hit, f"每日·{quest}·前往")
        e.sleep(3)
        if not action(e):
            e.note("没有找到可安全升级的目标或材料不足", skipped=True)
        else:
            # 只核对这一行，勾选「每日任务 + 宝箱」时才会领取奖励。
            go_home(e)
            _open_tasks(e)
            confirmed, _ = _find_daily_row(e, quest)
            if confirmed:
                e.note(f"{quest}已完成（1/1）")
            else:
                e.note("已尝试，未确认 1/1，今天不再重复", skipped=True)
    go_home(e)


def _tasks_daily(e: Engine) -> None:
    with e.step("daily"):
        _open_tasks(e)
        claimed = _claim_task_column(e, "每日")
        chest = _claim_chests(e, "每日")
        e.note(f"每日：{'任务已领' if claimed else '没有可领的任务'}；{chest}")


ADV_HOME = (2370, 1376)             # 主页右下「冒险」
ADV_CHEST = (1828, 827)             # 辉煌航迹左边那个宝箱（x N 小时数）
COLLECT_TITLE_ROI = (400, 330, 1800, 180)   # 「搜集物资」窗标题
COLLECT_X = (1972, 366)             # 「搜集物资」窗右上 X
ADV_GLORY = (2059, 1010)            # 辉煌航迹
ADV_MATERIAL = (1176, 1264)         # 素材关卡
TRIAL_ISLAND = (1446, 953)          # 辉煌航迹里的「初始试炼」岛
TRIAL_PREPARE = (2178, 1105)        # 关卡的「战斗准备」
TRIAL_START = (2306, 1400)          # 组队页「试炼开始」
MAT_SWORD = (2138, 992)             # 素材关卡第 4 档右侧的绿色宝剑
MAT_SWEEP5 = (1359, 1245)           # 详情页「扫荡五次」
MAT_AGAIN5 = (1272, 1172)           # 扫荡结果窗「再扫5次」
MAT_CLOSE = (1838, 374)             # 扫荡结果窗右上 X
MAT_BACK = (60, 110)


def _enter_adventure(e: Engine) -> None:
    go_home(e)      # 回不去报 HomeLost，引擎强制重启游戏（以前这里自己再点 60 轮空白，2026-12-06 07:17 干点了 14 分钟）
    open_from_home(e, ADV_HOME, "冒险", "冒险", title_roi=(40, 40, 420, 170))


def _adv_chest(e: Engine) -> str:
    # 2026-12-10 22:46：网络慢时窗口 3 秒后才弹出来，当成「没打开」走了，窗口挂着挡住后面回主页
    if not _navigate(e, ADV_CHEST, "辉煌航迹的宝箱", lambda f: "冒险" in e.ocr_text((40, 40, 420, 170), f),
                     COLLECT_TITLE_ROI, ["搜集物资"]):
        return "宝箱没打开（可能为空）"
    e.sleep(1)
    if not tap_text(e, (1150, 1050, 500, 220), "领取", "搜集物资·领取"):
        e.tap(*COLLECT_X, "关掉搜集物资")
        return "宝箱里没有可领的东西"
    e.sleep(3)
    close_congrats(e)
    return "宝箱已领"


def _adventure_page(e, point, source, target):
    roi = (40, 40, 520, 170)
    return _navigate(e, point, target, lambda f: source in e.ocr_text(roi, f), roi, [target], 5)


def _adv_trial(e: Engine) -> str:
    if not _adventure_page(e, ADV_GLORY, "冒险", "辉煌航迹"):
        raise StepFailed("点了辉煌航迹，但没进去")
    if not _adventure_page(e, TRIAL_ISLAND, "辉煌航迹", "初始试炼"):
        raise StepFailed("没打开初始试炼的关卡列表")
    if not tap_text(e, (1850, 1000, 520, 200), "战斗准备", "战斗准备"):
        return "初始试炼没有「战斗准备」按钮"
    # 打过了按钮照样在，点了只闪一下「本日终极试炼次数已用尽」就消失（用户 2026-11-26）
    for _ in range(6):
        e.sleep(0.4)
        if "已用尽" in e.ocr_text((800, 500, 1400, 300)):
            return "初始试炼今天已经打过了"
    e.sleep(4)
    if not _trial_start(e):
        e.dev.back()
        e.sleep(3)
        return "进了组队页但没找到开始按钮，已退回"
    return _wait_trial_battle(e)


TRIAL_START_ROI = (1850, 1250, 800, 220)    # 组队页右下黄按钮「试炼开始」


def _trial_start(e: Engine) -> bool:
    """点「试炼开始」；按钮还在＝那一下没点上，再点（2026-12-06 22:40：停在组队页干等 4 分钟，记「战斗一直没结束」）。"""
    if not tap_text(e, TRIAL_START_ROI, "开始", "开战按钮"):
        return False
    for _ in range(3):
        e.sleep(3)
        if not tap_text(e, TRIAL_START_ROI, "开始", "开战按钮（再点）"):
            break
    return True


TRIAL_SKIP_ROI = (0, 200, 160, 140)     # 战斗画面左上「Skip」(60,271)，暂停键下面
TRIAL_CLOCK_ROI = (130, 90, 190, 70)    # 战斗倒计时「2:56」，不含右边的关卡名
TRIAL_DONE_ROI = (600, 100, 1400, 300)  # 点 Skip 后才会出的结算页标题「Trial Completed」
TRIAL_EXIT = (2130, 1405)               # 结算页右下「下一关」左边的退出图标；「下一关」不点（每天只打一次）


def _leave_trial_result(e: Engine, frame=None) -> bool:
    """Skip 之后的「Trial Completed」结算页：点退出图标，不点「下一关」。"""
    if not any("Completed" in t for t, _, _ in e.ocr_boxes(TRIAL_DONE_ROI, frame)):
        return False
    e.tap(*TRIAL_EXIT, "结算页退出图标")
    e.sleep(4)
    return True


def _wait_trial_battle(e: Engine, limit_s: float = 240) -> str:
    """等初始试炼打完回到关卡列表。

    樱境 2026-11-28：战斗偶尔卡住——倒计时不走、画面不会自己结束，要点左侧「Skip」手动跳过。
    倒计时两次读数一样（停了）或者打了 90 秒还没完，就点 Skip；Skip 不在就不点。
    """
    # 用户 2026-12-01：以前每 5~8 秒才看一次，打完要干等；改成每秒看一次，一回到列表 / 出结算页就走。
    # 倒计时同一个读数持续 5 秒以上才算停了（每秒读，相邻两次读数相同不代表卡住）。
    start = time.monotonic()
    last_clock, clock_since, skips = None, 0.0, 0
    while time.monotonic() - start < limit_s:
        if has_text(e, (40, 40, 520, 170), "初始试炼"):
            return "初始试炼已打完" + (f"（战斗卡住，点了 {skips} 次 Skip）" if skips else "")
        frame = e.frame()
        if _leave_trial_result(e, frame):
            continue
        skip = next(((x, y) for t, x, y in e.ocr_boxes(TRIAL_SKIP_ROI, frame) if "skip" in t.lower()), None)
        if not skip:
            close_congrats(e)
            e.sleep(1)
            continue
        clock = "".join(ch for ch in e.ocr_text(TRIAL_CLOCK_ROI, frame) if ch.isdigit())
        if clock != last_clock:
            last_clock, clock_since = clock, time.monotonic()
        frozen = bool(clock) and time.monotonic() - clock_since >= 5
        if frozen or time.monotonic() - start > 90:
            why = f"倒计时停在 {clock[:-2]}:{clock[-2:]}" if frozen and len(clock) >= 3 else "打了 90 秒还没结束"
            if skips >= 3:      # 2026-12-06 08:28：Skip 点了 19 次都没反应（游戏本身卡死），交给引擎重启游戏重做这一段
                raise HomeLost(f"初始试炼战斗卡死（{why}，Skip 点了 {skips} 次没反应）")
            e.log(f"初始试炼战斗卡住（{why}），点 Skip 跳过", "warn")
            e.tap(skip[0], skip[1], "Skip")
            skips += 1
            last_clock = None
            e.sleep(3)
            continue
        e.sleep(1)
    raise StepFailed("初始试炼的战斗一直没结束" + ("（点了 Skip 也没回到关卡列表）" if skips else ""))


# 素材关卡分两大类（2026-12-13 用户：漏了「元素试炼」）：左上标签「角色素材 / 元素试炼」，点右边的「三」弹下拉框切换；
# 游戏记着上次停在哪一类，两类的左列图标位置一样，所以先认大类、再点左列（12-13 05:05 停在元素试炼，点「礼物挑战」的位置点成了暗之元素试炼塔）
# 左列图标：角色素材 7 个、元素试炼 6 个。id → (大类, 图标中心 y, 红缎带标题里认哪些字)；面板里点图标选（选项 material_type）
MAT_TYPE_X = 106
MAT_TYPES = {
    "shield": ("char", 508, ("镇守", "鎮守")),
    "sword": ("char", 622, ("冲锋", "衝鋒", "冲鋒", "衝锋")),
    "aim": ("char", 735, ("精准", "精準")),
    "cross": ("char", 847, ("应援", "應援")),
    "arrows": ("char", 960, ("轰炸", "轟炸")),
    "heart": ("char", 1073, ("礼物", "禮物")),
    "exp": ("char", 1185, ("经验", "經驗")),
    "fire": ("elem", 508, ("火之",)),
    "water": ("elem", 622, ("水之",)),
    "wind": ("elem", 735, ("风之", "風之")),
    "earth": ("elem", 847, ("土之",)),
    "light": ("elem", 960, ("光之",)),
    "dark": ("elem", 1073, ("暗之",)),
}
MAT_RIBBON_ROI = (560, 470, 620, 120)      # 红缎带上的「xx挑战」/「x之元素试炼塔」
MAT_CAT_ROI = (10, 270, 270, 90)           # 左上标签：现在是哪一大类
MAT_CAT_MENU = (324, 314)                  # 标签右边的「三」
MAT_CAT_MENU_ROI = (230, 390, 320, 180)    # 弹出的下拉框（角色素材 / 元素试炼 两行）
MAT_CATS = {"char": ("角色素材", ("角色",)), "elem": ("元素试炼", ("元素",))}      # 大类 → (名字, 标签 / 下拉框里认哪些字)
# 元素试炼每座塔 6 关（关卡1–4 + 两个带名字的关），列表一屏放不下第 6 关：前 5 关在列表顶上点，第 6 关先上滑到底再点
ELEM_SWORD_X = 2111
ELEM_ROWS_TOP = (610, 743, 878, 1012, 1145)
ELEM_ROW_LAST = 1198
ELEM_DETAIL_TITLE_ROI = (1300, 310, 1200, 80)      # 关卡详情页右上「暗之元素试炼塔 关卡4」


def _mat_kind(e: Engine) -> str:
    kind = str(e.option("material_type", "exp") or "").strip().lower()      # 旧版是填字，默认 "EXP"
    return kind if kind in MAT_TYPES else "exp"


def _elem_stage(e: Engine) -> int:
    try:
        n = int(e.option("element_stage", 6))
    except (TypeError, ValueError):
        n = 6
    return n if 1 <= n <= 6 else 6


def _mat_type_on(e: Engine, kind: str) -> bool:
    title = "".join(text for text, _, _ in e.ocr_boxes(MAT_RIBBON_ROI))
    return any(w in title for w in MAT_TYPES[kind][2])


def _mat_cat_on(e: Engine, cat: str) -> bool:
    label = "".join(text for text, _, _ in e.ocr_boxes(MAT_CAT_ROI))
    return any(w in label for w in MAT_CATS[cat][1])


def _mat_pick_cat(e: Engine, cat: str) -> None:
    if _mat_cat_on(e, cat):
        return
    name, words = MAT_CATS[cat]
    for attempt in range(3):
        if attempt and not any(_mat_cat_on(e, key) for key in MAT_CATS):
            raise StepFailed("不在素材关卡列表，停止切换大类")
        e.tap(*MAT_CAT_MENU, "素材关卡大类")
        e.sleep(2)
        if not tap_text(e, MAT_CAT_MENU_ROI, words[0], name):
            continue                    # 下拉框没弹出来（或这一下把它收起了），再点一次「三」
        e.sleep(6)                      # 切大类也有约 5 秒载入
        if _mat_cat_on(e, cat):
            return
    e.tap(*MAT_BACK, "返回冒险页")
    e.sleep(3)
    raise StepFailed(f"素材关卡没切到「{name}」")


def _mat_pick_type(e: Engine) -> None:
    kind = _mat_kind(e)
    cat, y, _ = MAT_TYPES[kind]
    _mat_pick_cat(e, cat)
    if _mat_type_on(e, kind):
        return
    for attempt in range(3):
        if attempt and not _mat_cat_on(e, cat):
            raise StepFailed("不在所选素材大类，停止切换类型")
        e.tap(MAT_TYPE_X, y, "素材关卡类型")
        e.sleep(6)                      # 切类型有约 5 秒载入
        if _mat_type_on(e, kind):
            return
    e.tap(*MAT_BACK, "返回冒险页")
    e.sleep(3)
    raise StepFailed("素材关卡没切到面板里选的那一种")


def _elem_detail_ok(e: Engine, kind: str, stage: int) -> bool:
    title = "".join(text for text, _, _ in e.ocr_boxes(ELEM_DETAIL_TITLE_ROI))
    if not any(w in title for w in MAT_TYPES[kind][2]):
        return False
    numbered = re.search(r"[关關]卡\s*(\d)", title)
    return bool(numbered) and int(numbered.group(1)) == stage if stage <= 4 else not numbered


def _mat_open_stage(e: Engine) -> bool:
    """点开要扫的那一关的详情页。角色素材＝第 4 档；元素试炼＝面板选的第几关（element_stage）。"""
    kind = _mat_kind(e)
    if MAT_TYPES[kind][0] != "elem":
        for _ in range(3):
            e.tap(*MAT_SWORD, "第 4 档的宝剑")
            e.sleep(4)
            if not _mat_cat_on(e, "char"):
                return has_text(e, (60, 40, 520, 170), "关卡")
        return False
    stage = _elem_stage(e)
    if stage == 6:
        e.dev.swipe(1800, 1100, 1800, 600, 500)
        y = ELEM_ROW_LAST
    else:
        e.dev.swipe(1800, 700, 1800, 1150, 500)     # 列表可能停在底部（游戏记着），先拉回顶上
        y = ELEM_ROWS_TOP[stage - 1]
    e.sleep(1.5)
    for _ in range(3):
        e.tap(ELEM_SWORD_X, y, f"元素试炼第 {stage} 关的宝剑")
        e.sleep(4)
        if _elem_detail_ok(e, kind, stage):
            return True
        if not _mat_cat_on(e, "elem") or not _mat_type_on(e, kind):
            break
    if not _mat_cat_on(e, "elem"):      # 进了别的关：退回列表，不扫
        e.tap(*MAT_BACK, "返回素材关卡")
        e.sleep(3)
    return False


def _adv_material(e: Engine) -> str:
    if not _adventure_page(e, ADV_MATERIAL, "冒险", "素材关卡"):
        raise StepFailed("点了素材关卡，但没进去")
    left = _first_int(e, (900, 330, 760, 90))
    if left <= 0:
        e.tap(*MAT_BACK, "返回冒险页")
        e.sleep(3)
        return "今天素材关卡挑战次数已经用完"
    _mat_pick_type(e)
    if not _mat_open_stage(e):
        e.tap(*MAT_BACK, "返回冒险页")
        e.sleep(3)
        raise StepFailed("素材关卡没打开要扫的那一关")
    if not tap_text(e, (1050, 1180, 700, 140), "扫荡五次", "扫荡五次"):
        e.tap(*MAT_BACK, "返回冒险页")
        e.sleep(3)
        return "详情页没有「扫荡五次」，已退回"
    e.sleep(3)
    for _ in range(10):
        # 2026-12-09：结果窗多了「额外获得」，滚完才出「扫荡完成」和按钮；等它出来再找「再扫」，不然滚到一半就当成扫完了
        if not _wait_texts(e, SWEEP_RESULT_ROI, ["扫荡完成", "不足"], timeout=SWEEP_RESULT_WAIT_S):
            raise StepFailed("无法确认素材扫荡结果，不重复扫荡")
        if not tap_text(e, (1050, 1110, 500, 130), "再扫", "再扫5次"):
            break
        e.sleep(2.5)
    ran_out = has_text(e, (700, 850, 1200, 240), "剩余次数不足")
    _dismiss_sweep(e, MAT_CLOSE)
    e.tap(*MAT_BACK, "返回冒险页")
    e.sleep(3)
    return "素材关卡扫荡到次数用完" if ran_out else "素材关卡扫荡完成"


def adventure(e: Engine) -> None:
    if e.wants("chest"):
        with e.step("chest"):
            _enter_adventure(e)
            e.note(_adv_chest(e))
    if e.wants("glory_trial"):
        with e.step("glory_trial"):
            if not e.wants("chest"):
                _enter_adventure(e)
            e.note(_adv_trial(e))
            go_home(e)
    if e.wants("material"):
        with e.step("material"):
            _enter_adventure(e)
            e.note(_adv_material(e))
    with e.step("back"):
        go_home(e)


ARRIVE_HOME = (2449, 1113)          # 主页右侧「降临」
ARRIVE_CARD = (755, 803)            # 降临大厅左边那张 EVENT 卡
MEMORY_CARD = (1750, 853)           # 降临大厅右边那张「记忆档案馆」卡（2026-12-03 实测；进去要加载约 10 秒）
ARRIVE_CARDS = {"event": (ARRIVE_CARD, "降临"), "memory": (MEMORY_CARD, "记忆档案馆")}
TAB_X, TAB_YS = 227, (254, 366, 477, 588)   # 左列分类图标，自上而下；本期有几类就几个（没有的分类不占位，下面的往上挪）
LIST_X, LIST_YS = 588, (388, 612, 842, 1075, 1305, 1535)   # 左列活动条目（先滑到顶）；点一下只是选中，名字在中间面板
# 樱境 2026-12-11：滑到底时最后一条（12 条遗迹的暗之遗迹(魔法)）只露上半截在 1450–1600，旧的 5 行点不到它，22:30 两次一直没找到；早上碰巧滑得没那么底才找到
STAGE_X, STAGE_Y1, STAGE_DY = 1975, 545, 180   # 通关奖励第 n 张卡左边的绿色关卡图标：y = 545 + 180*(n-1)，只露出 5 张
STAGE_LAST_Y = 1230                # 通关奖励滑到底后末行。详情页右侧翻页箭头被悬浮窗遮住，不点
STAGE_SWEEP5 = (1440, 1243)         # 关卡详情「扫荡五次」：体力不够 5 次时游戏按最多能扫的次数扣（用户 2026-11-25）
STAGE_SWEEP1 = (1880, 1243)         # 关卡详情「掃蕩」单次（繁体 OCR 读不出，按坐标点）
SWEEP_AGAIN5 = (1279, 1186)         # 扫荡结果窗「再扫5次」
SWEEP_CLOSE = (1845, 380)           # 扫荡结果窗右上 X（不点「再扫1次」，免得体力不够弹购买）
# 活动页/关卡页顶栏「32 /200」（这两页多一个代币栏，整排左移）；个位数常被 OCR 漏掉，换几个框各读一次
STAMINA_ROIS = [(1380, 85, 320, 75), (1420, 80, 300, 90), (1480, 85, 200, 80)]
ARRIVE_LIST_ROI = (60, 240, 720, 200)
# 左列分类名（列表头显示当前那个）。降临：期间活动（沙漏）/ 降临活动（剑，复刻，有的期没有）/ 循环活动 / 角色体验；
# 记忆档案馆：记忆活动关卡（沙漏）/ 记忆降临关卡（剑）
ARRIVE_TABS = ["期间活动", "循环活动", "角色体验", "降临活动", "记忆活动关卡", "记忆降临关卡"]
ARRIVE_NAME_ROI = (1100, 300, 500, 120)
ARRIVE_DIFFICULTY_ROI = (1560, 268, 290, 151)
NURSE = "vampire_nurse"
STAGE_TITLE_ROI = (1300, 290, 1100, 80)
STAGE_ROI = (1100, 1150, 1460, 160)
SWEEP_RESULT_ROI = (600, 300, 1400, 1000)
# 记忆档案馆里锁着的那期，中间面板有「解锁」(1430,758)，一点就扣 1 把记忆活动之钥——这里只点左列条目和右列关卡图标，绝不点中间


def _wait_text(e: Engine, roi: tuple[int, int, int, int], needle: str, timeout: float = 15) -> bool:
    """页面切换有加载时间：反复读，读到为止（最多 timeout 秒）。"""
    return _wait_texts(e, roi, [needle], timeout) is not None


def _stamina(e: Engine, frame=None) -> int | None:
    frame = e.frame() if frame is None else frame
    for roi in STAMINA_ROIS:
        text = e.ocr_text(roi, frame=frame)
        if "/" not in text:
            continue
        # 取斜杠前的第一个数：OCR 会把「148 / 200」读成「148 3/200」，紧挨斜杠的那个是假的
        nums = re.findall(r"\d+", text[:text.rindex("/")])
        if nums:
            return int(nums[0])
    return None


def _stamina_after(e: Engine, before: int, cost: int, most: int) -> tuple[int, int]:
    """扫完后按体力真实扣了多少算扫了几次（0..most 次，等的这几秒最多回 1 点）；返回（扫后体力, 实际扫了几次）。
    结果窗「再扫5次」点了有时没生效，窗里还是上一次的「扫荡完成」，按窗计数会多算（2026-12-04 08:10 实测）。"""
    seen = None
    for _ in range(4):
        seen = _stamina(e)
        if seen is not None:
            for k in range(most, -1, -1):
                if before - k * cost - 1 <= seen <= before - k * cost + 2:
                    return seen, k
        e.sleep(1)
    raise StepFailed(f"掃蕩后体力读成 {seen}，扫前 {before}、单次 {cost}，对不上 0~{most} 次，停下免得乱点")


def arrive_catalog(e: Engine) -> dict:
    """flow.yaml 里 arrive_plan 选项带的「降临关卡目录」：分类（areas）和本期活动（events）。"""
    spec = next((o for o in e.options_spec if o.get("id") == "arrive_plan"), {})
    return spec.get("catalog") or {}


def arrive_items(e: Engine) -> list[dict]:
    """可选活动只认活动 ID；隐藏的档案馆旧清单仍可指定稀有掉落关和次数。"""
    cat = arrive_catalog(e)
    areas = {a["id"]: a for a in cat.get("areas", [])}
    events = {v["id"]: v for v in cat.get("events", [])}
    spec = next((o for o in e.options_spec if o.get("id") == "arrive_plan"), {})
    plan = e.options.get("arrive_plan")
    # 兼容仅更新游戏包的旧客户端。过期目标按原有降级顺序回到默认活动。
    if isinstance(plan, list) and plan and all(isinstance(it, dict) and it.get("ev") in cat.get("retired", []) for it in plan):
        plan = None
    plan = plan if isinstance(plan, list) and plan else spec.get("default") or []
    items = []
    for it in plan:
        ev = events.get((it or {}).get("ev"))
        if not ev or ev.get("area") not in areas:
            continue
        stages = ev.get("stages") or []
        area = areas[ev["area"]]
        if not stages or area.get("manual"):
            continue
        if area.get("pick") is not False:
            items.append({"ev": ev, "area": area, "stage": len(stages), "times": 0, "down": True})
            continue
        n = int(it.get("stage") or len(stages))
        if not 1 <= n <= len(stages):
            continue
        items.append({"ev": ev, "area": area, "stage": n,
                      "times": max(0, int(it.get("times") or 0)), "down": bool(it.get("down", True))})
    return items


def _open_area(e: Engine, area: dict) -> bool:
    """主页 → 降临 → 左卡（降临）或右卡（记忆档案馆）→ 左列切到 area 的分类。本期没有这个分类返回 False。"""
    card, title = ARRIVE_CARDS[area.get("card", "event")]
    go_home(e)
    open_from_home(e, ARRIVE_HOME, "降临", "降临", title_roi=(40, 40, 460, 170))
    # 游戏记得上次停在哪个页签，先等页面出来（任一分类名出现），再切到要的那个（2026-12-03）
    # 樱境 2026-12-11 22:46 / 23:11：网差，点卡后弹断线窗，点确认后还停在大厅，旧代码不再点卡，等满 25 秒记失败。现在没进去就再点卡。
    if not _navigate(e, card, f"大厅「{title}」卡", lambda f: "降临" in e.ocr_text((40, 40, 460, 170), f),
                     ARRIVE_LIST_ROI, ARRIVE_TABS, 15):
        raise StepFailed(f"「{title}」页没有出来")
    tab = area["tab"]
    if has_text(e, ARRIVE_LIST_ROI, tab):
        return True
    for y in TAB_YS:
        e.tap(TAB_X, y, "左列分类图标")
        if _wait_text(e, ARRIVE_LIST_ROI, tab, timeout=4):
            return True
    return False


def _event_shown(e: Engine, ev: dict) -> bool:
    """中间面板上的活动名是不是 ev。match 可以写一串字，也可以写几段（都要有）：
    2026-12-09 周年庆循环活动一次开了 12 个（火 / 水 / 风 / 土 / 光 / 暗 × 物理 / 魔法），只写「魔法」会认到别的属性头上。"""
    if ev.get("id") == NURSE:
        frame = e.settled_frame()
        name = _nurse_text(e.ocr_text(ARRIVE_NAME_ROI, frame))
        return (name == ev["name"] and
                _nurse_text(e.ocr_text(ARRIVE_DIFFICULTY_ROI, frame)) == f"难度{ev['difficulty']}")
    parts = ev["match"] if isinstance(ev["match"], list) else [ev["match"]]
    text = e.ocr_text(ARRIVE_NAME_ROI)
    return all(p in text for p in parts)


def _wait_event(e: Engine, ev: dict, timeout: float) -> bool | None:
    """等中间面板变成 ev。断线窗盖住了返回 None（已点确认，这一条要重点）。"""
    end = time.monotonic() + timeout
    while True:
        if _event_shown(e, ev):
            return True
        if e.see("net_confirm"):
            net_ok(e)
            e.sleep(2)
            return None
        if time.monotonic() > end:
            return False
        e.sleep(0.8)


LIST_PAGES = 4          # 左列一屏 5 条，最多往下翻几屏（周年庆 12 条要翻 2 屏）
_EVENT_SLOT: dict[str, tuple[int, int]] = {}   # 活动 id → 上次在第几屏第几条找到（引擎常驻，下一轮先点那条）


def _slot_file(e: Engine):
    f = getattr(e, "_daily_file", None)          # runs/daily_state_<pack>.json 旁边
    return f.with_name("arrive_slots_sakura_eden.json") if f else None


def _slot_get(e: Engine, ev: dict) -> tuple[int, int] | None:
    """上次在第几屏第几条找到的。存盘（用户 2026-12-12）：引擎重启后第一轮也不用一条条点。换期后位置变了，点不中就照旧从头找、再记新的。"""
    key = ev.get("id") or str(ev["match"])
    if key not in _EVENT_SLOT and _slot_file(e):
        try:
            import json
            _EVENT_SLOT.update({k: tuple(v) for k, v in json.loads(_slot_file(e).read_text(encoding="utf-8")).items()})
        except (OSError, ValueError, TypeError):
            pass
    slot = _EVENT_SLOT.get(key)
    return slot if slot and 0 <= slot[0] < LIST_PAGES and 0 <= slot[1] < len(LIST_YS) else None


def _slot_put(e: Engine, ev: dict, page: int, row: int) -> None:
    _EVENT_SLOT[ev.get("id") or str(ev["match"])] = (page, row)
    if _slot_file(e):
        try:
            import json
            _slot_file(e).write_text(json.dumps(_EVENT_SLOT, ensure_ascii=False), encoding="utf-8", newline="\n")
        except OSError:
            pass


def _list_top(e: Engine) -> None:
    e.dev.swipe(LIST_X, 500, LIST_X, 1400, 300)
    e.dev.swipe(LIST_X, 500, LIST_X, 1400, 300)
    e.sleep(1.5)


def _list_down(e: Engine) -> None:
    e.dev.swipe(LIST_X, 1300, LIST_X, 500, 700)
    e.sleep(1.5)


def _try_entry(e: Engine, ev: dict, y: int) -> bool:
    """点一条，读中间面板的名字。点的时候断线窗弹出来（樱境 2026-12-11 22:44：网差，窗挡着一路点下去 20 条都没认到），点确认后重点这一条。"""
    for _ in range(3):
        seen = e.popups_cleared
        e.tap(LIST_X, y, "活动条目")
        # 2026-12-09 22:45：手机慢的时候认一次字要 3 秒多，只等 3 秒会「上一条的名字刚读出来、手已经点了下一条」，
        # 停在别的活动上还当成对了（要扫暗之遗迹(魔法)，进的是水之遗迹(物理)）。等久一点，认到后隔一会儿再看一眼还是不是它。
        got = _wait_event(e, ev, 3.5)
        if got:
            e.sleep(1)
            if _event_shown(e, ev):
                return True
        if got is not None and e.popups_cleared == seen:
            return False
    return False


def _pick_event(e: Engine, ev: dict) -> bool:
    """左列条目卡上没有活动名：滑到顶，一条条点，读中间面板的名字，对上了就停；一屏没有就往下翻。
    上次在哪条找到的先点那条（12 条遗迹的暗之遗迹(魔法)在最后，一条条点要 70 秒，网差时中途常被断线打断）。"""
    if _event_shown(e, ev):
        return True
    if ev.get("id") == NURSE:
        # 2027-01-01 的第三行是可扫活动，前两行不进关。换位时仍按标题和难度找。
        _list_top(e)
        if _try_entry(e, ev, LIST_YS[2]):
            return True
    if ev.get("last_entry"):
        # 神之焰在一次性纪念塔之后。先直达末行，列表改版时仍须核对标题。
        _list_down(e)
        if _try_entry(e, ev, 1440):
            return True
    slot = _slot_get(e, ev)
    if slot:
        _list_top(e)
        for _ in range(slot[0]):
            _list_down(e)
        if _try_entry(e, ev, LIST_YS[slot[1]]):
            return True
    _list_top(e)
    for page in range(LIST_PAGES):
        if page:
            _list_down(e)
        for row, y in enumerate(LIST_YS):
            if _try_entry(e, ev, y):
                _slot_put(e, ev, page, row)
                return True
    return False


ARRIVE_LEFT_ROI = (1180, 400, 360, 80)   # 活动页中间活动名下面的绿色倒计时「13d 03:21:25」


def _note_left(e: Engine, ev: dict) -> None:
    """樱境 2026-12-06：停在某个降临活动的活动页时读官方倒计时，面板的结束倒计时按它算。一天读一次，读不出不算失败。"""
    if ev.get("until") and not e.done_today(f"deadline:{ev['id']}"):
        until = deadlines.parse_until(ev["until"])
        if e.note_deadline(ev["id"], ev["name"], ARRIVE_LEFT_ROI, "left", expect=until[0] if until else None):
            e.mark_today(f"deadline:{ev['id']}")


def _note_other_lefts(e: Engine) -> None:
    """清单里没排到的当期活动（面板「换一个」里能选的）也去活动页看一眼倒计时：只切分类、点条目，不进关卡。一天一次。
    同一分类里结束时间一样的（2026-12-11：循环活动 12 条遗迹都到 12-30 09:00）只看一条，不然每轮多点 12 次、首页一排一样的倒计时。"""
    cat = arrive_catalog(e)
    areas = {a["id"]: a for a in cat.get("areas", [])}
    events = cat.get("events", [])
    seen = {(ev.get("area"), ev.get("until")) for ev in events if e.done_today(f"deadline:{ev['id']}")}
    no_area = set()                                   # 本期没有的分类：里面的条目都不用再找
    for ev in events:
        area = areas.get(ev.get("area"))
        group = (ev.get("area"), ev.get("until"))
        if not ev.get("until") or _ended(ev) or not area or area.get("pick") is False or group in seen or area["id"] in no_area:
            continue
        try:
            opened = _open_area(e, area)
            if opened and _pick_event(e, ev):
                _note_left(e, ev)
                _event_balance(e, ev)
                seen.add(group)
            else:
                e.log(f"活动倒计时：本期没找到「{ev['name']}」", "warn")
                e.mark_today(f"deadline:{ev['id']}")
                if not opened:
                    no_area.add(area["id"])
        except StepFailed as err:
            e.log(f"活动倒计时没读成「{ev['name']}」：{err}", "warn")


def _on_stage_page(e: Engine) -> bool:
    return has_text(e, (40, 40, 260, 140), "关卡") and has_text(e, STAGE_ROI, "扫荡五次")


def _goto_stage(e: Engine, n: int, ev: dict) -> bool:
    """从通关奖励列表两端定位，进入后核对关号，绝不在详情页盲点翻页。"""
    total = len(ev["stages"])
    y = STAGE_Y1 + STAGE_DY * (n - 1)
    if n > 5:
        y = STAGE_LAST_Y - STAGE_DY * (total - n)
    header = (40, 40, 260, 140)
    list_title = "记忆档案" if ev["area"].startswith("m_") else "降临"
    for attempt in range(3):
        # 末行和详情页单扫按钮重叠，返回失败或活动变了都不能再滑、再点。
        if (attempt or ev.get("id") == NURSE) and not (has_text(e, header, list_title) and _event_shown(e, ev)):
            return False
        if total > 5:
            start, end = (1300, 460) if n > 5 else (460, 1300)
            e.dev.swipe(2000, start, 2000, end, 500)
            e.sleep(2)
            if attempt and not has_text(e, header, list_title):
                return False
        e.tap(STAGE_X, y, f"第 {n} 个关卡")
        t0 = time.monotonic()
        while time.monotonic() - t0 < 8:
            e.sleep(1)
            if not has_text(e, header, "关卡"):
                continue
            title = e.ocr_text(STAGE_TITLE_ROI)
            if ev.get("id") == NURSE:
                if _nurse_text(title) == f"{ev['name']}关卡{n}":
                    return True
                continue
            number = re.search(r"关卡\s*(\d+)", title)
            if not number:
                continue
            actual = int(number.group(1))
            if actual == n:
                return True
            # 列表没滑到位不等于目标关不可扫，退回重选，不能直接降关。
            mismatch = f"「{ev['name']}」要进第 {n} 关，实际打开第 {actual} 关"
            if total <= 5 or attempt == 2:
                raise StepFailed(f"{mismatch}，未扫荡")
            e.log(f"{mismatch}，返回列表重新定位", "warn")
            e.dev.back()
            e.sleep(2.5)
            break
    return False


def _single_sweep_green(frame) -> bool:
    b, g, r = frame[1215:1265, 1770:1960, :3].mean(axis=(0, 1))
    return g - max(r, b) >= 40


def _stage_cost(e: Engine, n: int) -> int:
    """只读绿色单扫按钮的价格，五次总价仅用于复核。"""
    frame = e.settled_frame()
    if not _single_sweep_green(frame):
        text = e.ocr_text(STAGE_ROI, frame)
        if not any(s in text for s in ("未解锁", "前一关", "扫荡五次")):
            raise StepFailed(f"关卡{n}未显示扫荡区")
        return 0
    price = e.ocr_text((1620, 1190, 155, 104), frame).strip()
    if price.isdecimal() and int(price) > 0:
        return int(price)

    # 降临切关后偶尔读不到单价。避开闪电图标，在同一帧核对关号和两个数字。
    e.log(f"关卡{n}单次体力首次读到 {price[:12]!r}，重新识别", "warn")
    for _ in range(2):
        e.sleep(0.5)
        frame = e.settled_frame()
        number = re.search(r"关卡\s*(\d+)", e.ocr_text(STAGE_TITLE_ROI, frame))
        if not number or int(number.group(1)) != n or not _single_sweep_green(frame):
            raise StepFailed(f"复核关卡{n}时无法确认关号或单扫按钮，未扫荡")
        single = e.ocr_text((1660, 1208, 110, 69), frame).strip()
        five = e.ocr_text((1240, 1208, 130, 69), frame).strip()
        if single.isdecimal() and five.isdecimal() and int(single) > 0 and int(single) * 5 == int(five):
            return int(single)
        e.log(f"关卡{n}体力复核未通过，单次 {single[:12]!r}，五次 {five[:12]!r}", "warn")
    raise StepFailed(f"读不出关卡{n}的单次体力")


def _sweep_result(e: Engine) -> tuple[int, bool] | None:
    """等扫荡结果窗，返回（这次扫了几次, 是否体力不足）；没出窗＝这关扫不了（灰按钮）。"""
    if not _wait_texts(e, SWEEP_RESULT_ROI, ["扫荡完成", "不足"], timeout=SWEEP_RESULT_WAIT_S):
        return None
    e.sleep(0.7)
    text = e.ocr_text(SWEEP_RESULT_ROI)
    m = re.search(r"扫荡\s*(\d+)\s*次", text)
    if not m:
        raise StepFailed(f"扫荡结果窗读不出次数：{text[:40]}")
    return int(m.group(1)), "不足" in text


def _dismiss_sweep(e, point):
    for _ in range(3):
        e.tap(*point, "关掉扫荡结果")
        e.sleep(2)
        text = e.ocr_text(SWEEP_RESULT_ROI)
        if "扫荡完成" not in text and "剩余次数不足" not in text:
            return
    raise StepFailed("扫荡结果窗仍未关闭")


def _close_sweep(e: Engine) -> None:
    _dismiss_sweep(e, SWEEP_CLOSE)
    if not _on_stage_page(e):
        e.sleep(2)
        if not _on_stage_page(e):
            raise StepFailed("关闭扫荡结果后未回到关卡页")


def _sweep_five(e: Engine, now: int, cost: int, cap: int | None = None) -> int | None:
    """点「扫荡五次」，够体力（且没超过 cap 次）就在结果窗里接着「再扫5次」。返回一共扫了几次；None＝这关扫不了。"""
    if not _on_stage_page(e):
        raise StepFailed("不在关卡页，没法扫荡")
    e.tap(*STAGE_SWEEP5, "扫荡五次")
    total = 0
    for _ in range(12):
        got = _sweep_result(e)
        if got is None:
            if total:
                raise StepFailed("点了再扫后没看到扫荡结果窗")
            return None
        total += got[0]
        if got[1] or now - total * cost < cost or (cap is not None and total + 5 > cap):
            break
        e.tap(*SWEEP_AGAIN5, "再扫5次")
        e.sleep(2)
    _close_sweep(e)
    return total


def _sweep_one(e: Engine) -> int | None:
    e.tap(*STAGE_SWEEP1, "掃蕩一次")
    got = _sweep_result(e)
    if got is None:
        return None
    _close_sweep(e)
    return got[0]


def _nurse_text(text: str) -> str:
    return re.sub(r"\s+", "", text).translate(str.maketrans("護臨難關戰鬥掃蕩備３", "护临难关战斗扫荡备3"))


def _nurse_cost(e: Engine, ev: dict, n: int, frame) -> int:
    """难度 3 是活动标签。每次点击前须确认详情属于同一活动、同一关。"""
    if _nurse_text(e.ocr_text(STAGE_TITLE_ROI, frame)) != f"{ev['name']}关卡{n}":
        raise StepFailed("未确认吸血鬼护士再临的关卡标题，停止扫荡")
    bar = _nurse_text(e.ocr_text(STAGE_ROI, frame))
    if "扫荡五次" not in bar or "战斗准备" not in bar:
        raise StepFailed("未找到扫荡区，不进入战斗")
    if not _single_sweep_green(frame):
        return 0
    prices = [int(x) for x in re.findall(r"\d+", bar)]
    if len(prices) != 2 or prices[1] != ev["stages"][n - 1] or prices[1] * 5 != prices[0]:
        raise StepFailed("单次和五次体力不符，停止扫荡")
    return prices[1]


def _nurse_sweep(e: Engine, five: bool) -> int:
    """真机单扫遇两次断线，第一次等待结束后结算才出现。只延长等待，不重发。"""
    point = STAGE_SWEEP5 if five else STAGE_SWEEP1
    expect = 5 if five else 1
    e.tap(*point, f"吸血鬼护士再临扫荡 {expect} 次")
    got = _sweep_result(e)
    if got is None:
        e.log("等待吸血鬼护士再临的扫荡结算，不重复点击", "warn")
        got = _sweep_result(e)
    if not got or got[0] != expect or got[1]:
        raise StepFailed("护士扫荡结果未确认，停止操作")
    _close_sweep(e)
    return got[0]


def _sweep_stage(e: Engine, n: int, key: str, times: int, *,
                 nurse: dict | None = None) -> tuple[int, int | None, int | None, bool, int]:
    """在第 n 关的关卡页上扫到体力不够（times>0 时最多扫到今天一共 times 次）。
    返回（扫了几次, 扫前体力, 扫后体力, 这关能不能扫, 单次体力）。"""
    cost = _nurse_cost(e, nurse, n, e.settled_frame()) if nurse else _stage_cost(e, n)
    if not cost:
        return 0, None, None, False, 0
    first = last = None
    swept = retried = 0
    for _ in range(40):
        now = _stamina(e)
        if now is None:
            raise StepFailed("读不出体力")
        if nurse and last is not None and now not in (last, last + 1):
            raise StepFailed("护士关卡体力与上次结算不符，停止操作")
        first = now if first is None else first
        last = now
        left = times - e.counts_today().get(key, 0) if times else None
        if now < cost or (left is not None and left <= 0):
            break
        if nurse:
            frame = e.settled_frame()
            current = _stamina(e, frame)
            if (_ended(nurse) or _nurse_cost(e, nurse, n, frame) != cost
                    or current not in (now, now + 1)):
                raise StepFailed("扫荡前画面或体力已变化，停止操作")
            now = current
            # 五连也只点一组，关闭结果后重新核对详情。剩余不足五次时只点单扫。
            got = _nurse_sweep(e, now >= cost * 5 and (left is None or left >= 5))
        else:
            got = _sweep_five(e, now, cost, left) if left is None or left >= 5 else _sweep_one(e)
        if got is None:
            # 樱境 2026-12-11 23:35：扫荡其实扫了（体力 419 → 319），结果窗被断线窗顶掉，旧代码当「这关扫不了」往第 4 关降，又被断线踢出去。
            # 没看到结果窗时先按体力看扫没扫；没扫、还在关卡页就再点一次。
            after = _stamina(e)
            if after is not None and after <= now - cost + 2:
                real = min(5, max(1, round((now - after) / cost)))
                e.log(f"没看到扫荡结果窗，按体力 {now} → {after} 算扫了 {real} 次")
                swept += real
                e.add_count(key, real)
                last = after
                if not _on_stage_page(e):
                    raise StepFailed("断线后不在关卡页了")
                continue
            if after is None:
                raise StepFailed("无法确认扫荡后的体力，不重复扫荡")
            if not retried and after >= now and _on_stage_page(e):
                retried = 1
                continue
            return swept, first, last, False, cost
        last, real = _stamina_after(e, now, cost, got)
        if nurse and real != got:
            raise StepFailed("护士扫荡次数和体力变化不一致，停止操作")
        if real != got:
            e.log(f"结果窗算的是扫了 {got} 次，按体力 {now} → {last} 实际是 {real} 次")
        swept += real
        e.add_count(key, real)
        if nurse and (last < cost or (left is not None and real >= left)):
            break
    return swept, first, last, True, cost


# 樱境 2026-12-03 手机虚拟屏实测：主页顶栏体力「+」→「购买体力」窗：每次 x120，「本日可购买次数：10/10」，
# 中间「31 → 151」（买完会有多少），下面 − / 滑条 / + / MAX，滑条下「1 / 10」是这次要买几次，底部「钻石 100 购买」。
# 价格随次数涨，面板不标价，只提醒要花钻石。
STAMINA_PLUS = (1807, 120)          # 主页顶栏体力右边的 +
STAMINA_DLG_ROI = (620, 380, 1320, 460)     # 标题「购买体力」+「本日可购买次数 剩/总」
STAMINA_PICK_ROI = (1000, 1040, 560, 90)    # 滑条下「n / 10」
STAMINA_MORE = (1666, 1034)         # +
STAMINA_LESS = (760, 1034)          # −
STAMINA_BUY = (1380, 1192)          # 购买
STAMINA_CLOSE = (1920, 398)         # 右上 X


def _stamina_dialog(e: Engine) -> tuple[int, int] | None:
    """购买体力窗开着就返回（今天还能买几次, 每天共几次）。"""
    m = re.search(r"可购买次数\D*(\d+)\s*/\s*(\d+)", e.ocr_text(STAMINA_DLG_ROI))
    return (int(m.group(1)), int(m.group(2))) if m else None


def _stamina_pick(e: Engine) -> int | None:
    """滑条下「n / 10」里的 n（这次要买几次）：左边那个数。"""
    frame = e.settled_frame()
    # 1280×800 下窄框可能漏掉细的「1」。只在同一帧扩大上下范围复核，左边可能连着斜线。
    for roi in (STAMINA_PICK_ROI, (1000, 980, 560, 195)):
        boxes = [(s.strip(), x) for s, x, y in e.ocr_boxes(roi, frame) if 1060 <= y <= 1110]
        left = [s.rstrip("/") for s, x in boxes if 1130 <= x < 1200 and re.fullmatch(r"[0-9]{1,2}/?", s)]
        right = [s for s, x in boxes if 1220 <= x <= 1290 and re.fullmatch(r"[0-9]{1,2}", s)]
        if len(left) == len(right) == 1:
            return int(left[0]) if 1 <= int(left[0]) <= int(right[0]) <= 10 else None
    return None


def _open_stamina_dialog(e: Engine) -> tuple[int, int]:
    for attempt in range(3):
        if attempt:
            frame = e.settled_frame()
            if "可购买次数" in e.ocr_text(STAMINA_DLG_ROI, frame):
                break
            if not e.see("home", frame):
                raise StepFailed("已离开主页，不重复点体力 +")
        with e.allow_spend("买体力"):
            e.tap(*STAMINA_PLUS, "顶栏体力 +")
        if _wait_texts(e, STAMINA_DLG_ROI, ["可购买次数"], timeout=15):
            break
    else:
        raise StepFailed("点了顶栏体力 +，没弹出「购买体力」窗")
    got = _stamina_dialog(e)
    if not got:
        e.tap(*STAMINA_CLOSE, "关购买体力窗")
        raise StepFailed(f"购买体力窗读不出今天还能买几次：{e.ocr_text(STAMINA_DLG_ROI)[:60]}")
    return got


def _buy_stamina(e: Engine, want: int) -> tuple[int, str]:
    """按选项每天买 want 次体力。已买几次看窗里「本日可购买次数 剩/总」，重跑不会多买。返回（这次买了几次, 说明）。"""
    left, total = _open_stamina_dialog(e)
    bought = total - left
    need = min(want - bought, left)
    if need <= 0:
        e.tap(*STAMINA_CLOSE, "关购买体力窗")
        e.sleep(1.5)
        return 0, (f"今天已买 {bought} 次（设的 {want} 次）" if bought >= want else f"今天买不了了（已买 {bought} 次）")
    for _ in range(need - 1):
        e.tap(*STAMINA_MORE, "买体力次数 +")
        e.sleep(0.5)
    pick = None
    for _ in range(4):
        e.sleep(0.6)
        pick = _stamina_pick(e)
        if pick is None:
            continue
        if pick == need:
            break
        e.tap(*(STAMINA_MORE if pick < need else STAMINA_LESS), "调买体力次数")
    if pick != need:
        e.tap(*STAMINA_CLOSE, "关购买体力窗")
        raise StepFailed(f"购买体力窗里次数读成 {pick}，要买 {need} 次，没敢点购买")
    e.sleep(0.7)
    with e.allow_spend("买体力"):               # 关奖励窗那一下落在窗标题「购买体力」的位置上，一起放行
        e.tap(*STAMINA_BUY, f"购买体力 {pick} 次")
        e.sleep(3)
        close_congrats(e)
    after = _stamina_dialog(e) or _open_stamina_dialog(e)      # 买完窗口可能还开着，也可能关了
    e.tap(*STAMINA_CLOSE, "关购买体力窗")
    e.sleep(1.5)
    done = total - after[0] - bought
    if done <= 0:
        raise StepFailed(f"点了购买体力 {pick} 次，「本日可购买次数」没变（{after[0]}/{after[1]}），钻石可能不够")
    return done, f"买了 {done} 次体力（今天共 {bought + done} 次）"


def _ended(ev: dict, now: float | None = None) -> bool:
    """目录里写的结束时间（until）已经过了：不用再进游戏找（用户 2026-12-11：活动结束了就下架，防止目录没及时更新）。"""
    end = deadlines.parse_until(ev.get("until") or "")
    return bool(end) and end[0] <= (time.time() if now is None else now)


# 樱境 2026-12-25：明月前的圣诞老人。仅玩家明确选择这一期才进实战。
SANTA = "moon_santa"
SECOND_DROP = (1210, 1084)
SANTA_TEAM_STAGE = (70, 865, 700, 100)
SANTA_RESULT = [(100, 285, 360, 110), (1370, 375, 440, 115), (1360, 660, 420, 120)]


def _held_count(e: Engine, frame, token: str) -> str:
    # 活动文案滚动时，道具提示上下会相差约 90 像素，须同时核对名称和数量。
    text = e.ocr_text((799, 551, 730, 507), frame).replace(" ", "").replace(",", "")
    if token not in text:
        return ""
    count = re.search(r"拥有数量[：:]?(\d+)", text)
    return count[1] if count else ""


def _cork_count(e: Engine, frame) -> str:
    return _held_count(e, frame, "木塞弹")


def _candy_count(e: Engine, frame) -> str:
    return _held_count(e, frame, "金太郎糖")


def _read_held_token(e: Engine, ev: dict) -> str:
    """这期顶栏只有体力，离开活动前长按一次掉落物读取拥有数量。"""
    if not _wait_event(e, ev, 8):
        raise StepFailed(f"未确认{ev['name']}，取消长按")
    x, y = SECOND_DROP
    e.guard_tap(x, y, "查看" + ev["token"]["name"], e.settled_frame())
    with ThreadPoolExecutor(max_workers=1) as pool:
        press = pool.submit(e.dev.swipe, x, y, x, y, 3100)
        e.sleep(1.65)
        frame = e.frame()
        press.result()
    e.sleep(.5)
    return _candy_count(e, frame) if ev["id"] == NURSE else _cork_count(e, frame)


def _santa_title(text: str, ev: dict, n: int) -> bool:
    return re.sub(r"\s+", "", text) == f"{ev['name']}关卡{n}"


def _santa_detail(e: Engine, ev: dict, n: int, frame) -> tuple[int, bool]:
    if not _santa_title(e.ocr_text(STAGE_TITLE_ROI, frame), ev, n):
        raise StepFailed(f"未确认「{ev['name']}」关卡{n}，不出战")
    cost = ev["stages"][n - 1]
    bar = e.ocr_text(STAGE_ROI, frame)
    nums = [int(s) for s in re.findall(r"\d+", bar)]
    stamina = _stamina(e, frame)
    if stamina is None or "扫荡五次" not in bar or "战斗准备" not in bar or nums != [cost * 5, cost]:
        raise StepFailed(f"关卡{n}未确认体力或战斗按钮，未出战")
    return stamina, _single_sweep_green(frame)


def _santa_team(e: Engine, ev: dict, n: int, frame) -> bool:
    return ("组队" in e.ocr_text((35, 60, 390, 140), frame)
            and _santa_title(e.ocr_text(SANTA_TEAM_STAGE, frame), ev, n)
            and "战斗开始" in e.ocr_text((2100, 1345, 455, 140), frame)
            and e.ocr_text((2170, 1371, 114, 85), frame).strip() == str(ev["stages"][n-1]))


def _santa_prepare_ready(e: Engine, ev: dict, n: int, before: int, frame) -> bool:
    if not _bright_button(frame, 2245, 1243):
        return False
    try:
        stamina, green = _santa_detail(e, ev, n, frame)
    except StepFailed:
        return False
    return not green and stamina >= ev["stages"][n - 1] and before <= stamina <= before + 1


def _prepare_santa_team(e: Engine, ev: dict, n: int, before: int) -> None:
    """准备偶尔不响应。只在连续两帧仍是原关详情时补一次，不代替组队页核验。"""
    cost = ev["stages"][n - 1]
    e.tap(2245, 1243, f"圣诞关卡{n} 战斗准备")
    e.sleep(2)
    confirmed = False
    for poll in range(12):
        frame = e.settled_frame()
        if _santa_team(e, ev, n, frame):
            return
        # 留出切页时间，只在第 3、4 次检查时复读详情，避免慢加载时反复识字。
        if poll == 2:
            confirmed = _santa_prepare_ready(e, ev, n, before, frame)
        elif poll == 3 and confirmed and _santa_prepare_ready(e, ev, n, before, frame) and not _ended(ev):
            e.tap(2245, 1243, f"复核圣诞关卡{n}后再点战斗准备")
            e.sleep(2)
            continue
        e.sleep(1)
    raise StepFailed(f"组队页未确认圣诞关卡{n}和消耗 {cost}，未开始战斗")


def _santa_result(e: Engine, n: int, frame) -> tuple[int, int] | None:
    leave = e.see("santa_exit", frame)
    if not leave or leave.brightness < .8:
        return None
    text = e.ocr_spots(SANTA_RESULT, frame).replace(" ", "")
    if re.search(rf"关卡{n}(?!\d)", text) and "关卡通关" in text and "获得道具" in text:
        return leave.x, leave.y
    return None


def _wait_santa_result(e: Engine, ev: dict, n: int, limit: float = 240) -> None:
    """剧情快进和红色退出箭头只在本次战斗中有效。结算前不点重试或下一关。"""
    end = time.monotonic() + limit
    stories = 0
    # 12-25 真机第一次按开始没有响应。只在仍停留于同一组队页时补点，进入剧情后禁止回点。
    recheck = time.monotonic() + 7
    attempts = 1
    while time.monotonic() < end:
        frame = e.settled_frame()
        leave = _santa_result(e, n, frame)
        if leave:
            e.sleep(.8)
            e.tap(*leave, "通关结算，退出到活动列表")
            return
        skip = e.see("santa_story", frame)
        if skip and skip.brightness > .8 and stories < 4:
            e.tap(skip.x, skip.y, "跳过圣诞关卡剧情")
            stories += 1
            e.sleep(2)
        elif not stories and time.monotonic() >= recheck:
            if not _santa_team(e, ev, n, frame):
                recheck = end
                continue
            if attempts >= 3:
                raise StepFailed("战斗开始没有响应，已停止挑战")
            e.tap(2400, 1410, "复核组队页后再点战斗开始")
            recheck = time.monotonic() + 7
            attempts += 1
        else:
            e.sleep(1)
    raise StepFailed(f"关卡{n}未确认胜利结算，停止连续挑战")


def _wait_santa_list(e: Engine, ev: dict, n: int) -> None:
    """通关退出后可能还有剧情。只在这一场的返回途中快进，禁止在未知页面补点。"""
    skips = 0
    retries = 0
    previous = None
    remaining = 15
    while remaining:
        frame = e.settled_frame()
        skip = e.see("santa_story", frame)
        if skip and skip.brightness > .8 and skips < 4:
            e.tap(skip.x, skip.y, "跳过圣诞关卡通关后的剧情")
            skips += 1
            remaining = 15  # 快进后重新给活动列表留足加载时间
            e.sleep(2)
            continue
        # 断线重连后第一下退出可能无响应。两帧都认到原关通关和同一红箭头才补点。
        if not skips and retries < 2:
            leave = _santa_result(e, n, frame)
            if leave and previous and all(abs(a - b) <= 10 for a, b in zip(leave, previous)):
                e.tap(*leave, "复核原关结算后再点退出")
                retries += 1
                previous = None
                e.sleep(2)
                continue
            previous = leave
        if (ev["name"] in e.ocr_text(ARRIVE_NAME_ROI, frame)
                and "降临" in e.ocr_text((40, 40, 260, 140), frame)):
            return
        remaining -= 1
        e.sleep(1)
    raise StepFailed("已结算，但没有回到圣诞活动列表")


def _santa_stage(e: Engine, ev: dict, n: int, key: str, times: int):
    """入口和出口都在同一关详情页。只要单扫可用就走原来的扫荡流程。"""
    cost = ev["stages"][n - 1]
    first, green = _santa_detail(e, ev, n, e.settled_frame())
    if first < cost:
        return 0, first, first, True, cost
    if green:
        return _sweep_stage(e, n, key, times)
    done, now = 0, first
    while now >= cost and (not times or e.counts_today().get(key, 0) < times):
        if _ended(ev):
            raise StepFailed("圣诞活动已结束")
        if done:
            now, green = _santa_detail(e, ev, n, e.settled_frame())
            if green:
                more, _, last, ok, price = _sweep_stage(e, n, key, times)
                return done + more, first, last, ok, price
            if now < cost:
                break
        _prepare_santa_team(e, ev, n, now)
        e.tap(2400, 1410, f"关卡{n} 战斗开始")
        e.log(f"等待关卡{n}战斗结束（本关已打 {done} 次）")
        _wait_santa_result(e, ev, n)
        e.sleep(2)
        _wait_santa_list(e, ev, n)
        if not _goto_stage(e, n, ev):
            raise StepFailed("已结算，未回到原关卡，不再出战")
        now, used = _stamina_after(e, now, cost, 1)
        if used != 1:
            raise StepFailed("战斗后体力变化未确认，不再出战")
        done += 1
        e.add_count(key, 1)
        e.log(f"圣诞关卡{n} 实战通关 {done} 次，剩余体力 {now}")
    return done, first, now, True, cost


def arrive_fallback(e: Engine, items: list[dict]) -> list[dict]:
    """清单之外的「降级」顺序：① 有结束时间、还没结束的当期活动 ② 面板能选、没写结束时间的 ③ 记忆档案馆的往期活动。
    每条都从最高关往下降。要手动打的分类（角色体验）不扫。"""
    cat = arrive_catalog(e)
    areas = {a["id"]: a for a in cat.get("areas", [])}
    used = {it["ev"]["id"] for it in items}
    if NURSE in used:
        return []  # 只消费在明确选中的活动内，不改扫其他活动。
    tiers: list[list[dict]] = [[], [], []]
    for ev in cat.get("events", []):
        area = areas.get(ev.get("area"))
        stages = ev.get("stages") or []
        if not area or area.get("manual") or not stages or ev["id"] in used or ev["id"] in (SANTA, NURSE) or _ended(ev):
            continue
        tier = 2 if area.get("pick") is False else 0 if ev.get("until") else 1
        tiers[tier].append({"ev": ev, "area": area, "stage": len(stages), "times": 0, "down": True})
    return tiers[0] + tiers[1] + tiers[2]


def _arrive_one(e: Engine, it: dict, r: dict, first: dict, quiet: bool = False) -> None:
    """扫清单里的一条（或降级时目录里的一条）。r 是这一段共用的账本：体力、停在哪、扫了什么、跳过什么。
    quiet：降级时找不到的不往「跳过」里写（目录里十几条，写出来太长）。"""
    ev, area, top, times = it["ev"], it["area"], it["stage"], it["times"]
    special = ev["id"] == SANTA
    previous = r["last"]
    costs = [c for c in ev.get("stages", []) if c]
    low = min(costs) if costs else r.get("floor")     # 一关都没量过的（记忆档案馆）按目录里最便宜的一关算
    if r["last"] is not None and low and r["last"] < low:
        return                                        # 体力已经不够扫这个活动的哪一关了
    if _ended(ev):
        r["skipped"].append(f"{ev['name']}（已结束）")
        return
    key = f"arrive:{ev['id']}:{top}"
    if times and e.counts_today().get(key, 0) >= times:
        r["done"].append(f"{ev['name']} 关卡{top} 今天已满 {times} 次")
        return
    if area["id"] in r["no_area"]:
        return
    if r["here"] != ev["id"]:
        r["here"] = None
        if not _open_area(e, area):
            r["no_area"].add(area["id"])
            if not quiet:
                r["skipped"].append(f"{area['name']}（本期没有这个分类）")
            return
        found = _pick_event(e, ev)
        known = e.deadline(ev["id"])
        if not found and known and known.get("end", 0) > time.time():
            # 樱境 2026-12-11 22:30：选的暗之遗迹(魔法)没找到就改扫了火之遗迹，300 多体力花在别的材料上。
            # 游戏自己的倒计时说它还没结束，那多半是没点到 / 被断线打断：重进一次再找，还找不到才降级。
            e.log(f"没找到「{ev['name']}」，但它的倒计时还没到，重进降临再找一次", "warn")
            found = _open_area(e, area) and _pick_event(e, ev)
        if not found:
            if not quiet:
                r["skipped"].append(f"{ev['name']}（本期没有）")
            return
        r["here"] = ev["id"]
        _note_left(e, ev)
    r["found"] = True
    for n in (range(top, 0, -1) if it["down"] else [top]):
        grey = f"arrive_grey:{ev['id']}:{n}"
        if special:
            if r["last"] is not None and r["last"] < costs[n - 1]:
                continue
            key = f"arrive:{ev['id']}:{n}"
        elif ev["id"] == NURSE:
            if r["last"] is not None and r["last"] < costs[n - 1]:
                continue
            key = f"arrive:{NURSE}:{n}"
        elif it["down"] and n > 1 and e.done_today(grey):
            continue                                  # 今天已经试过这关扫不了（没打过）：不再进去等 30 秒，直接看下一关
        if not _goto_stage(e, n, ev):
            # 只有确认仍在同一活动列表时才继续。关号不符或画面未知时不能盲点。
            if (it["down"] and not special and ev["id"] != NURSE
                    and has_text(e, (40, 40, 260, 140), "降临") and _event_shown(e, ev)):
                r["skipped"].append(f"{ev['name']} 关卡{n}（无法进入）")
                continue
            raise StepFailed(f"进不去「{ev['name']}」第 {n} 关的关卡页")
        if special:
            swept, first_now, now, ok, cost = _santa_stage(e, ev, n, key, times)
            if not ok:
                raise StepFailed("圣诞关卡扫荡未确认，停止操作")
        elif ev["id"] == NURSE:
            swept, first_now, now, ok, cost = _sweep_stage(e, n, key, times, nurse=ev)
        else:
            swept, first_now, now, ok, cost = _sweep_stage(e, n, key, times)
        r["start"] = first_now if r["start"] is None else r["start"]
        r["last"] = now if now is not None else r["last"]
        if swept:
            r["done"].append(f"{ev['name']} 关卡{n} {swept} 次")
        elif ok:
            r["done"].append(f"{ev['name']} 关卡{n} 体力不够（每次 {cost}）")
        if not ok:
            r["skipped"].append(f"{ev['name']} 关卡{n}（扫荡按钮是灰的）")
            e.mark_today(grey)
        e.dev.back()                                  # 关卡页 → 活动页（返回键最稳）
        e.sleep(2.5)
        if times and e.counts_today().get(key, 0) >= times:
            break
        if ev["id"] == NURSE and not _wait_event(e, ev, 12):
            raise StepFailed("未回到吸血鬼护士再临难度 3，停止切关")
        if special and not _wait_event(e, ev, 12):
            raise StepFailed("未回到圣诞活动列表，停止切关")
        if r["last"] is not None and low and r["last"] < low:
            break
    if r["here"] == ev["id"] and (not quiet or r["last"] != previous):
        _event_balance(e, ev)


def arrive(e: Engine) -> None:
    """从所选活动最高关开始，扫不了或体力不够就降关，仍有体力才改扫其他活动。"""
    items = arrive_items(e)
    if not items:
        raise StepFailed("降临清单是空的：去面板「计划」页选要扫的关卡")
    with e.step("buy"):
        want = max(0, int(e.option("stamina_buy", 0) or 0))
        if not want:
            e.note("设的是不买体力", skipped=True)
        else:
            go_home(e)
            n, msg = _buy_stamina(e, want)
            e.note(msg, skipped=not n)
    with e.step("hourglass"):
        go_home(e)
        r = {"start": None, "last": None, "here": None, "found": False, "done": [], "skipped": [], "no_area": set(),
             "floor": min((c for ev in arrive_catalog(e).get("events", []) for c in ev.get("stages") or [] if c), default=None)}
        for it in items:
            _arrive_one(e, it, r, first=items[0]["ev"])
        # 分级降级（用户 2026-12-11）：选的活动结束了 / 本期没有 / 关卡都是灰的、体力还剩，就按目录往下找别的活动扫，确保体力花出去
        chosen = items[0]["ev"]
        special = chosen["id"] == SANTA and not _ended(chosen)
        extra = [] if special else arrive_fallback(e, items)
        floor = min((c for it in extra for c in it["ev"].get("stages", []) if c), default=None)
        if extra and (r["last"] is None or (floor is not None and r["last"] >= floor)):
            got = len(r["done"])
            for it in extra:
                _arrive_one(e, it, r, first=items[0]["ev"], quiet=True)
            if len(r["done"]) > got:
                r["done"][got] = "改扫 " + r["done"][got]
        msg = f"{'、'.join(r['done']) or '没扫'}，体力 {r['start']} → {r['last']}"
        if r["skipped"]:
            msg += f"；跳过：{'、'.join(r['skipped'])}"
        if not r["found"] and chosen["id"] == NURSE:
            raise StepFailed("未找到吸血鬼护士再临难度 3，未改扫其他活动，请检查降临目标")
        if not r["found"]:
            raise StepFailed(f"清单里的关卡和目录里别的活动本期都没有：{'、'.join(r['skipped'])}。去面板换关卡")
        e.note(msg)
        _note_other_lefts(e)
    with e.step("back"):
        go_home(e)


GLORY_ARENA = (2450, 940)           # 主页右侧「竞技」
GLORY_CARD = (1987, 1184)           # 竞技页最下面「荣耀之巅」
GLORY_CHEST = (2420, 1400)          # 荣耀之巅页右下宝箱（紫色代币，点开即到手）
GLORY_FIGHT = (488, 1149)           # 左侧「挑战」
GLORY_PLUS = (737, 1012)            # 「今日可挑战次数」右边黄色 +
GLORY_BUY_OK = (1601, 1045)         # 购买次数弹窗「购买」
GLORY_BUY_CANCEL = (1002, 1048)     # 购买次数弹窗「取消」
BUY_TRIES_ROI = (500, 300, 1560, 900)   # 「购买挑战次数」弹窗（荣耀之巅、竞技场同一种窗）
TEAM_BTN = (2186, 1400)             # 组队页右下黄按钮：下一队 → 下一队 → 开始配对（绿色「一键组队」绝不点）
SETTLE_BACK = (1165, 1270)          # 积分结算里圆形粉色返回
GLORY_LEFT_ROIS = [(0, 960, 900, 110), (440, 960, 350, 110)]   # 单框会把「0/5」读成「/0 5」，换框重读
GLORY_SCORE_ROI = (420, 580, 400, 70)
TEAM_BTN_ROI = (2050, 1330, 500, 140)
TEAM_TITLE_ROI = (20, 40, 400, 160)        # 左上「组队」；框太扁会只读出「组」


def _page_text(e, roi, frame):
    if isinstance(roi, list):
        return " ".join(e.ocr_text(box, frame) for box in roi)
    return e.ocr_text(roi, frame)


def _wait_texts(e: Engine, roi: tuple[int, int, int, int] | list[tuple[int, int, int, int]], needles: list[str],
                timeout: float = 15) -> str | None:
    """反复读 roi，返回第一个出现的 needle；中途断线就点确认。"""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        t = time.monotonic()
        frame = e.settled_frame()
        end += time.monotonic() - t          # 粉色加载动画放着的时间不算（网络卡，等它好）
        text = _page_text(e, roi, frame)
        for n in needles:
            if n in text:
                return n
        if e.see("net_confirm"):
            net_ok(e)
            e.sleep(2)
        e.sleep(1)
    return None


def _glory_left(e: Engine) -> int | None:
    frame = e.frame()
    for roi in GLORY_LEFT_ROIS:
        m = re.search(r"(\d+)\s*/\s*5", e.ocr_text(roi, frame=frame))
        if m:
            return int(m.group(1))
    return None


def _glory_score(e: Engine) -> int | None:
    m = re.search(r"(\d+)[\s/]*/[\s/]*\d+", e.ocr_text(GLORY_SCORE_ROI))     # OCR 有时读成「7415/ /8200」
    return int(m.group(1)) if m else None


GLORY_SEASON_ROI = (0, 1105, 700, 90)        # 竞技页「荣耀之巅」那行左端：「S19 赛季倒数 11d 17:28:04」/ 休赛「S20 开赛倒数 1d 00:30:36」
GLORY_LOCK_ROI = (1560, 1230, 760, 110)      # 休赛时荣耀之巅卡片变灰，中间写「系统暂时关闭中」


class GloryClosed(StepFailed):
    """樱境：荣耀之巅休赛（一个赛季结束到下一个赛季开赛之间，卡片锁着进不去）。不是故障，各处接住后记「跳过」。"""
    not_a_fault = True          # 引擎补截「荣耀之巅」前后对比时遇到它只写一行日志，不记「没截到」


def _glory_season(e: Engine, frame: np.ndarray | None = None) -> dict | None:
    """停在竞技页时读荣耀之巅那行左端的赛季条 → {"season": "S20", "open": 赛季进行中?, "left": 倒计时原文}；读不出返回 None。"""
    frame = e.frame() if frame is None else frame
    text = " ".join(t for t, _, _ in e.ocr_boxes(GLORY_SEASON_ROI, frame))
    m = re.search(r"S\s*(\d{1,3})", text)
    left = re.search(r"(?:\d{1,3}\s*[dD天]\s*)?\d{1,2}\s*[:：]\s*\d{2}(?:\s*[:：]\s*\d{2})?", text)
    if "开赛" in text or "关闭" in e.ocr_text(GLORY_LOCK_ROI, frame):
        is_open = False
    elif "赛季" in text:
        is_open = True
    else:
        return None
    return {"season": f"S{m.group(1)}" if m else "", "open": is_open, "left": left.group(0) if left else ""}


def _note_glory_season(e: Engine) -> dict | None:
    """樱境（用户 2026-12-08）：荣耀之巅赛季也要倒计时，赛季中记「距结束」，休赛记「距开始」（面板倒计时卡；用户 12-08 晚：只有荣耀之巅区分开始 / 结束，别的活动不标）。
    两条各用一个 id，读到这一条就把另一条拿掉（开赛后不再挂着「已开启」）。读不出不算失败。"""
    try:
        s = _glory_season(e)
        if not s:
            return None
        key, other, label = (("glory_end", "glory_open", "距结束") if s["open"] else
                             ("glory_open", "glory_end", "距开始"))
        if s["open"]:
            _glory_new_season(e, s)
        if s["left"] and e.note_deadline(key, f"荣耀之巅 {s['season']}".strip(), None, "left", label=label, raw=s["left"]):
            e.forget_deadline(other)
        return s
    except Exception as err:
        e.log(f"荣耀之巅赛季时间没读成：{err}", "warn")
        return None


GLORY_ITEM = "pvp/glory"        # flow.yaml「竞技 › 荣耀之巅挑战」


def _glory_new_season(e: Engine, s: dict) -> None:
    """樱境（用户 2026-12-11：S20 12-09 开赛，两天没打）：休赛时「荣耀之巅挑战」被取消了勾，开赛后没人勾回来。
    休赛本来就自动跳过，用不着手动关；所以一看到新赛季（上次记的是「距开始」，或者赛季号变了）就自动勾回来，这一轮接着打。
    赛季中途玩家自己取消的勾不动。"""
    was_off = e.deadline("glory_open")
    last = (e.deadline("glory_end") or {}).get("name", "")
    if was_off or (s["season"] and last and not last.endswith(s["season"])):
        e.turn_on_item(GLORY_ITEM, f"荣耀之巅 {s['season']} 开赛了".strip())


# 大厅卡片也有「今日可挑战次数」，只看内页次数行和新赛季提示，避开两者之间的大厅文字。
GLORY_CONTINUE_ROI = (600, 1380, 1400, 200)
GLORY_ENTER_ROI = [GLORY_LEFT_ROIS[0], GLORY_CONTINUE_ROI]


def _enter_glory(e: Engine) -> None:
    open_from_home(e, GLORY_ARENA, "竞技", "竞技", title_roi=(40, 40, 400, 170))
    s = _note_glory_season(e)
    if s and not s["open"]:
        raise GloryClosed(f"荣耀之巅休赛中（{s['season']} 开赛倒数 {s['left'] or '没读出来'}），卡片锁着进不去，开赛后照常打")
    # 新赛季第一次进来先弹「新赛季，荣耀启程 / 当前段位 / 点选任一处继续」（2026-12-09 S20 开赛），不点就一直盖着
    hit = _navigate(e, GLORY_CARD, "荣耀之巅", lambda f: (_glory_season(e, f) or {}).get("open"),
                    GLORY_ENTER_ROI, ["今日可挑战次数", "任一处继续"], 15)
    if hit == "任一处继续":
        e.sleep(0.7)
        hit = _navigate(e, LOGIN_TAP_ANY, "关新赛季段位窗",
                        lambda f: "任一处继续" in e.ocr_text(GLORY_CONTINUE_ROI, f),
                        GLORY_ENTER_ROI, ["今日可挑战次数"], 15)
    if hit != "今日可挑战次数":
        raise StepFailed("没进荣耀之巅页")


def _glory_fight(e: Engine) -> None:
    """打一场：挑战 → 组队页按到「开始配对」→ 等段位画面 → 结算 → 返回。"""
    for _ in range(3):                  # 刚关完宝箱奖励窗，「挑战」有时点了没反应（2026-12-04 08:30 实测），还在本页就再点
        e.tap(*GLORY_FIGHT, "挑战")
        if _wait_texts(e, TEAM_TITLE_ROI, ["组队"], timeout=20):
            break
        close_congrats(e)
        if _glory_left(e) is None:
            # 樱境 2026-12-13 08:27 / 08:51：组队页加载慢，等过了才出来；这时已离开荣耀之巅页，以前直接记「没进组队页」，
            # 故障截图里却正停在组队页。离开了本页就再等一会儿组队页。
            if _wait_texts(e, TEAM_TITLE_ROI, ["组队"], timeout=15):
                break
            raise StepFailed("没进组队页")
    else:
        raise StepFailed("没进组队页")
    for _ in range(4):
        btn = _wait_texts(e, TEAM_BTN_ROI, ["开始配对", "下一队"], timeout=5)
        if btn == "开始配对":
            e.tap(*TEAM_BTN, "开始配对")
            break
        if btn is None:
            raise StepFailed("组队页右下按钮读不出来")
        e.tap(*TEAM_BTN, "下一队")
        e.sleep(1.5)
    else:
        raise StepFailed("点了几次「下一队」也没变成「开始配对」")
    rank_hint = (600, 1380, 1400, 200)
    if not _wait_texts(e, rank_hint, ["点选任一处继续"], timeout=150):
        raise StepFailed("等不到段位画面")
    settle = (900, 300, 760, 160)
    for attempt in range(3):
        e.sleep(1)
        frame = e.settled_frame()
        if attempt and "积分结算" in e.ocr_text(settle, frame):
            break
        if "点选任一处继续" in e.ocr_text(rank_hint, frame):
            e.tap(1280, 400, "点任一处继续")
        if _wait_texts(e, settle, ["积分结算"], timeout=10):
            break
    else:
        raise StepFailed("没到积分结算")
    e.sleep(0.7)
    e.tap(*SETTLE_BACK, "结算返回")
    for _ in range(6):
        if _wait_texts(e, (0, 960, 900, 110), ["今日可挑战次数"], timeout=5):
            break
        text = e.ocr_spots([(900, 300, 760, 160), HINT_ROI])
        if "积分结算" in text:                 # 返回没点上：再点（「重新配对」在旁边，不碰）
            e.tap(*SETTLE_BACK, "结算返回（再点）")
        elif "点选任一处继续" in text or "请点击任一处" in text:
            e.tap(1280, 400, "点任一处继续")
    else:
        raise StepFailed("结算后没回到荣耀之巅页")


def _glory_chest(e: Engine) -> bool:
    """奖励窗会晚好几秒才弹（2026-11-27 05:01 过了 6 秒才出来，盖住了次数）。"""
    got = bool(_navigate(e, GLORY_CHEST, "荣耀之巅宝箱",
                         lambda f: "今日可挑战次数" in e.ocr_text(GLORY_LEFT_ROIS[0], f),
                         (600, 1380, 1400, 200), ["请点击任一处"]))
    if got:
        e.sleep(1)
        close_congrats(e)
    return got


def _glory_fight_all(e: Engine, label: str) -> None:
    """用户规则：只管把次数打完，不看输赢。"""
    fights = 0
    for _ in range(8):
        left = _glory_left(e)
        for _ in range(3):              # 读不出多半是晚弹的奖励窗盖着：关掉再读
            if left is not None:
                break
            if e.see("net_confirm", threshold=0.85):   # 樱境 2026-12-11 20:24：打完一场弹断线窗盖住次数
                net_ok(e)
                e.sleep(3)
            elif not close_congrats(e):
                e.sleep(2)
            left = _glory_left(e)
        if left is None:
            raise StepFailed("读不出今日可挑战次数")
        if left <= 0:
            break
        _glory_fight(e)
        fights += 1
    e.note(f"{label}打了 {fights} 场" if fights else f"{label}没有次数了", skipped=not fights)


def _buy_tries(e: Engine, plus: tuple[int, int], ok: tuple[int, int], cancel: tuple[int, int], want: int) -> int:
    """荣耀之巅 / 竞技场：点黄色 + 弹「购买挑战次数」窗，一次买 1 次；已买几次看窗里「本日可购买次数 剩/总」，
    所以重跑不会多买。返回这次买了几次。"""
    bought_now = 0
    previous_left = None
    for _ in range(want + 1):
        # 樱境 2026-12-01 03:10：网络慢时购买窗 6 秒后才弹（故障图里窗已经开着），等到 15 秒
        # 樱境 2026-12-11 09:17：点 + 时正好弹断线窗，点掉确认后页面重载、购买窗没出来 → 再点一次 +
        for attempt in range(3):
            if attempt or previous_left is not None:
                frame = e.settled_frame()
                if "购买" in e.ocr_text(BUY_TRIES_ROI, frame):
                    break
                roi = ARENA_LEFT_ROI if plus == ARENA_PLUS else GLORY_LEFT_ROIS[0]
                if "可挑战次数" not in e.ocr_text(roi, frame):
                    raise StepFailed("无法确认挑战页，不重复点买次数 +")
            with e.allow_spend("买挑战次数"):
                e.tap(*plus, "买次数 +")
            if _wait_texts(e, BUY_TRIES_ROI, ["购买"], timeout=15):
                break
            e.sleep(2)
        else:
            raise StepFailed("没弹出购买次数的窗口")
        text = e.ocr_text(BUY_TRIES_ROI)
        m = re.search(r"可购买次数\D*(\d+)\s*/\s*(\d+)", text)
        if not m:
            e.tap(*cancel, "取消购买")
            raise StepFailed(f"购买窗读不出已买次数：{text[:60]}")
        left, total = int(m.group(1)), int(m.group(2))
        if previous_left is not None and left != previous_left - 1:
            raise StepFailed("无法确认上一次购买成功，不重复购买")
        bought = total - left
        if bought >= want or left <= 0:
            e.tap(*cancel, "取消购买（今天已买够）" if bought >= want else "取消购买（今天买不了了）")
            e.sleep(1.5)
            break
        e.sleep(0.7)
        with e.allow_spend("买挑战次数"):
            e.tap(*ok, f"购买第 {bought + 1} 次")
            e.sleep(2.5)
            close_congrats(e)
        bought_now += 1
        previous_left = left
    return bought_now


def _glory_buy(e: Engine, want: int) -> int:
    return _buy_tries(e, GLORY_PLUS, GLORY_BUY_OK, GLORY_BUY_CANCEL, want)


def glory(e: Engine) -> None:
    closed = False
    with e.step("enter"):
        go_home(e)
        try:
            _enter_glory(e)
        except GloryClosed as off:        # 休赛（用户 2026-12-08）：不报错，整段记跳过
            e.note(str(off), skipped=True)
            closed = True
    if closed:
        for sid in ("chest", "free", "buy", "extra"):
            with e.step(sid):
                e.note("休赛中", skipped=True)
        with e.step("back"):
            go_home(e)
        return

    if e.wants("chest"):
        with e.step("chest"):
            e.note("宝箱已领" if _glory_chest(e) else "宝箱没有可领的")

    if e.wants("free"):                 # free / buy / extra 是「配置」栏同一项「荣耀之巅挑战」，一起开关
        with e.step("free"):
            _glory_fight_all(e, "免费")

    want = max(0, int(e.option("glory_buy", 2) or 0))
    if e.wants("buy"):
        with e.step("buy"):
            if not want:
                e.note("选项设为不买", skipped=True)
            else:
                go_home(e)                      # 用户规则：免费打完先回主页再重进，再买
                _enter_glory(e)
                n = _glory_buy(e, want)
                e.note(f"买了 {n} 次" if n else "今天已经买够了", skipped=not n)

    if e.wants("extra"):
        with e.step("extra"):
            if want:
                _glory_fight_all(e, "买来的次数")
            else:
                e.note("没买次数", skipped=True)

    with e.step("back"):
        _glory_balance(e)
        go_home(e)


def collect(e: Engine) -> None:
    """最后一次登录：随时间累积、有上限的东西全部领一次（用户 2026-11-26）。
    辉煌航迹宝箱每小时 +1、上限 24；荣耀之巅宝箱的紫色代币也是挂着涨。早上那次冒险/荣耀之巅也会顺手领，不冲突。"""
    if e.wants("adv_chest"):
        with e.step("adv_chest"):
            go_home(e)
            _enter_adventure(e)
            e.note(_adv_chest(e))
    if e.wants("glory_chest"):
        with e.step("glory_chest"):
            go_home(e)
            try:
                _enter_glory(e)
            except GloryClosed as off:    # 休赛：宝箱也进不去，记跳过
                e.note(str(off), skipped=True)
            else:
                got = _glory_chest(e)
                e.note("荣耀之巅宝箱已领" if got else "荣耀之巅宝箱没有可领的", skipped=not got)
                _glory_balance(e)
    with e.step("back"):
        go_home(e)


# 只保留最新读数，不为统计跳转页面，不写前后截图。
DIAMOND = [{"id": "diamond", "num": (975, 95, 135, 55)}]
TOKEN = [{"id": "token", "num": (1770, 95, 185, 55)}]
GLORY_RANK = [{"id": "rank_all", "num": (240, 740, 160, 96)}]


def _read_balance(e: Engine, key, name, icon, read, *, until=0, season=""):
    try:
        quantity = read()
        if quantity:
            balances.save(e.pack_dir.name, e.data_root, key, quantity, name, icon, until=until, season=season)
    except (HomeLost, GameMaintenance):
        raise
    except (StepFailed, OSError, ValueError, cv2.error) as err:
        e.log(f"{name}未能更新：{err}", "warn")


def finish_balances(e: Engine) -> None:
    def diamond():
        frame = e.settled_frame()
        if e.see("home", frame):
            return e.read_counts(DIAMOND, frame)["diamond"]
    _read_balance(e, "diamond", "钻石", "items/home_diamond.png", diamond)


def _event_balance(e: Engine, ev: dict) -> None:
    token = ev.get("token")
    if not token or not ev.get("until"):
        return
    d = e.deadline(ev["id"])
    if not d or d.get("end", 0) <= time.time():
        return

    def count():
        if ev["id"] in (SANTA, NURSE):
            return _read_held_token(e, ev)
        if _event_shown(e, ev):
            return e.read_counts(TOKEN, e.settled_frame())["token"]
    _read_balance(e, ev["id"], token["name"], token["icon"], count, until=d["end"])


def _glory_balance(e: Engine) -> None:
    d = e.deadline("glory_end")
    if not d or d.get("end", 0) <= time.time():
        return

    def rank():
        if _glory_left(e) is not None:
            return e.read_counts(GLORY_RANK, e.settled_frame())["rank_all"]
    _read_balance(e, "glory_end", "总排名", "", rank, until=d["end"], season=d["name"])


HANDLERS = {
    "boot": boot,
    "gifts": gifts,
    "friends": friends,
    "mail": mail,
    "summon": summon,
    "contract": contract,
    "guild": guild,
    "guild_reward": guild_reward,
    "adventure": adventure,
    "arrive": arrive,
    "arena": arena,
    "glory": glory,
    "tasks": tasks,
    "banquet": banquet,
    "collect": collect,
}
