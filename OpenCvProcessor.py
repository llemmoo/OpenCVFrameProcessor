import socket
import cv2
import numpy as np
import json

recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
recv_sock.bind(("0.0.0.0", 9001))
send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
unity_addr = ("127.0.0.1", 9002)

ARUCO_DICT   = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
ARUCO_PARAMS = cv2.aruco.DetectorParameters()
ARUCO_PARAMS.minMarkerPerimeterRate      = 0.01
ARUCO_PARAMS.polygonalApproxAccuracyRate = 0.08
ARUCO_PARAMS.errorCorrectionRate         = 0.6
DETECTOR = cv2.aruco.ArucoDetector(ARUCO_DICT, ARUCO_PARAMS)

DISPLAY_MARKERS = { 0: {0,1,2,3}, 1: {4,5,6,7} }

SCREEN_DIMS = {
    0: (1512, 982),
    1: (1920, 1080),
}

MARKER_SIZES = {
    0: (100, 10),
    1: (80,  10),
}

def marker_corners_screen(mid, screen_id):
    sw, sh = SCREEN_DIMS[screen_id]
    marker_px, margin_px = MARKER_SIZES[screen_id]
    local = mid % 4
    half  = marker_px / 2
    cx, cy = {
        0: (margin_px + half,      margin_px + half),
        1: (sw - margin_px - half, margin_px + half),
        2: (sw - margin_px - half, sh - margin_px - half),
        3: (margin_px + half,      sh - margin_px - half),
    }[local]
    return [[cx-half,cy-half],[cx+half,cy-half],[cx+half,cy+half],[cx-half,cy+half]]

def homography_is_sane(H, fw, fh, screen_id):
    sw, sh = SCREEN_DIMS[screen_id]
    p = H @ np.array([fw/2, fh/2, 1.0])
    p /= p[2]
    return (0 < p[0] < sw) and (0 < p[1] < sh)

frame_buffer     = {}
last_H           = None
last_fw, last_fh = None, None
confirmed_screen = None
is_touching      = False

print("CV server listening on 9001...")

while True:
    data, addr = recv_sock.recvfrom(65535)

    if data[0] == 0x01:
        fid   = int.from_bytes(data[1:5], 'little')
        cidx  = int.from_bytes(data[5:7], 'little')
        total = int.from_bytes(data[7:9], 'little')

        if fid not in frame_buffer:
            frame_buffer[fid] = {}
        frame_buffer[fid][cidx] = data[9:]

        if len(frame_buffer[fid]) >= total:
            if len(frame_buffer[fid]) != total:
                del frame_buffer[fid]
                continue

            raw = b''.join(frame_buffer[fid][i] for i in range(total))
            del frame_buffer[fid]

            frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue

            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            frame = cv2.flip(frame, 1)
            fw, fh = frame.shape[1], frame.shape[0]

            corners, ids, _ = DETECTOR.detectMarkers(frame)
            print(f"Frame {fid}: {len(ids) if ids is not None else 0} detected")

            if ids is None or len(ids) < 2:
                continue

            ids_flat  = set(ids.flatten().tolist())
            screen_id = next((sid for sid, ms in DISPLAY_MARKERS.items()
                              if len(ids_flat & ms) >= 2), None)
            if screen_id is None:
                continue

            img_pts, scr_pts = [], []
            for i, mid in enumerate(ids.flatten()):
                if mid not in DISPLAY_MARKERS[screen_id]:
                    continue
                sc = marker_corners_screen(mid, screen_id)
                for j, c in enumerate(corners[i][0]):
                    img_pts.append([float(c[0]), float(c[1])])
                    scr_pts.append(sc[j])

            if len(img_pts) < 8:
                confirmed_screen = screen_id
                continue

            H, _ = cv2.findHomography(
                np.array(img_pts, dtype="float32"),
                np.array(scr_pts, dtype="float32"),
                cv2.RANSAC, 5.0
            )
            if H is None:
                continue

            p = H @ np.array([fw/2, fh/2, 1.0]); p /= p[2]
            print(f"  Sanity: ({p[0]:.0f}, {p[1]:.0f})")

            if is_touching:
                if homography_is_sane(H, fw, fh, screen_id):
                    confirmed_screen = screen_id
                    send_sock.sendto(json.dumps({
                        "type":      "screen_change",
                        "screen_id": screen_id,
                    }).encode(), unity_addr)
                    print(f"  Screen update → {screen_id}")
                continue

            if homography_is_sane(H, fw, fh, screen_id):
                last_H, last_fw, last_fh = H, fw, fh
                confirmed_screen = screen_id
                send_sock.sendto(json.dumps({
                    "type":      "homography",
                    "matrix":    H.flatten().tolist(),
                    "screen_id": screen_id,
                }).encode(), unity_addr)
                print(f"  OK → sent (screen {screen_id})")
            else:
                print("  REJECTED")

    elif data[0] == 0x02:
        if last_H is None or confirmed_screen is None:
            print("Touch dropped — no H yet")
            continue

        tx    = np.frombuffer(data[1:5], dtype=np.float32)[0]
        ty    = np.frombuffer(data[5:9], dtype=np.float32)[0]
        phase = data[9] if len(data) > 9 else 1
        event = {0: "tap_down", 1: "tap_hold", 2: "tap_up"}.get(phase, "tap_hold")

        if event == "tap_down":
            is_touching = True
        elif event == "tap_up":
            is_touching = False

        img_x = tx * last_fw
        img_y = ty * last_fh

        out    = last_H @ np.array([img_x, img_y, 1.0])
        out   /= out[2]
        sw, sh = SCREEN_DIMS[confirmed_screen]
        nx     = float(np.clip(out[0] / (sw - 1), 0.0, 1.0))
        ny     = float(np.clip(out[1] / (sh - 1), 0.0, 1.0))
        ny     = 1.0 - ny

        send_sock.sendto(json.dumps({
            "type":       "touch",
            "event_type": event,
            "screen_id":  confirmed_screen,
            "norm_x":     nx,
            "norm_y":     ny,
        }).encode(), unity_addr)
        print(f"Touch: {event} ({nx:.3f}, {ny:.3f})")