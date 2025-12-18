import argparse
from datetime import datetime
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="로컬 얼굴 스캔 CLI 봇")
    subparsers = parser.add_subparsers(dest="command", required=True)

    enroll_p = subparsers.add_parser("enroll", help="사용자 얼굴 템플릿 생성")
    enroll_p.add_argument("--user", required=True, help="사용자 ID")
    enroll_p.add_argument("--images", required=True, help="이미지 폴더 경로")
    enroll_p.add_argument("--out", default="data/users", help="템플릿 저장 루트")

    scan_p = subparsers.add_parser("scan", help="비디오에서 얼굴 매칭 수행")
    scan_p.add_argument("--user", required=True, help="사용자 ID")
    scan_p.add_argument("--url-file", required=True, help="비디오/URL 리스트 파일")
    scan_p.add_argument("--out", help="실행 결과를 저장할 디렉토리")
    scan_p.add_argument("--users-dir", default="data/users", help="템플릿 위치 루트")
    scan_p.add_argument("--fps", type=float, default=2.0, help="초당 추출 프레임")
    scan_p.add_argument("--topk", type=int, default=10, help="트랙당 상위 샘플 유지 수")
    scan_p.add_argument("--min-track-frames", type=int, default=5, help="유효 트랙 최소 프레임 수")
    scan_p.add_argument("--save-crops", action=argparse.BooleanOptionalAction, default=False, help="증거 얼굴 크롭 저장 여부")
    scan_p.add_argument("--crop-max", type=int, default=3, help="트랙당 저장할 최대 크롭 수")
    scan_p.add_argument("--th-low", type=float, help="유사도 LOW 기준")
    scan_p.add_argument("--th-high", type=float, help="유사도 HIGH 기준")
    scan_p.add_argument("--max-inputs", type=int, help="처리할 최대 입력 수")
    scan_p.add_argument("--min-samples-high", type=int, default=3, help="HIGH 판정에 필요한 최소 샘플 수")

    report_p = subparsers.add_parser("report", help="스캔 결과 HTML 리포트 생성")
    report_p.add_argument("--run", required=True, help="결과 디렉토리")

    return parser.parse_args()


def cmd_enroll(args: argparse.Namespace) -> None:
    from modules.enroll import enroll_user

    template_path = enroll_user(args.user, args.images, args.out)
    print(f"템플릿 저장 완료: {template_path}")


def cmd_scan(args: argparse.Namespace) -> None:
    from modules.scan import scan_sources

    out_dir = args.out
    if not out_dir:
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        out_dir = Path("data/runs") / f"{args.user}_{timestamp}"
    run_dir = scan_sources(
        user_id=args.user,
        url_file=args.url_file,
        out_dir=out_dir,
        template_dir=args.users_dir,
        fps=args.fps,
        topk=args.topk,
        min_track_frames=args.min_track_frames,
        save_crops=args.save_crops,
        crop_max=args.crop_max,
        threshold_low=args.th_low,
        threshold_high=args.th_high,
        max_inputs=args.max_inputs,
        min_samples_high=args.min_samples_high,
    )
    print(f"스캔 완료: {run_dir}")


def cmd_report(args: argparse.Namespace) -> None:
    from modules.report import render_report

    report_path = render_report(args.run)
    print(f"리포트 생성: {report_path}")


def main() -> None:
    args = parse_args()
    if args.command == "enroll":
        cmd_enroll(args)
    elif args.command == "scan":
        cmd_scan(args)
    elif args.command == "report":
        cmd_report(args)


if __name__ == "__main__":
    main()
