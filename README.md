# 한국 동전 인식

OpenCV 영상 처리로 사진에서 10원·50원·100원·500원 동전을 찾고, 종류별 개수와 합계를 보여 주는 Streamlit 앱입니다. 딥러닝이나 원격 인식 API를 사용하지 않습니다. 틀린 그림 찾기 탭에는 60초 게임이 있습니다.

## 로컬 실행 (Windows)

프로젝트 루트에서 실행합니다. `.venv`가 없을 때만 Python 3.13으로 가상환경을 만들고, 그 뒤 설치와 실행은 프로젝트 `.venv` Python만 사용합니다.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

로컬 실행에서는 예제·파일 업로드·카메라 입력을 사용할 수 있습니다. 사용자 사진은 메모리에서만 처리하며 파일로 저장하거나 외부 서비스로 보내지 않습니다.

## GitHub / Streamlit Community Cloud 준비

실제 GitHub 저장소 생성, push, 공개, Cloud 배포는 아직 하지 않았습니다. 진행 전에 저장소 공개 범위와 포함할 파일을 검토하세요. `.venv`, 개인 설정·비밀정보, 업로드 폴더는 `.gitignore` 대상입니다. `sample_images`의 이미지와 정답 CSV는 앱의 예제와 검증에 필요하므로 포함해야 합니다. 사용자 사진은 저장소에 넣지 마세요.

Community Cloud 배포 시 저장소 루트의 `requirements.txt`를 사용하고, 엔트리포인트는 `app.py`로 지정합니다. Python 버전 선택이 필요한 경우 로컬 검증과 같은 3.13을 선택하세요. 현재 앱은 별도의 비밀정보가 필요하지 않습니다.

Community Cloud에서는 `IS_STREAMLIT_CLOUD` 환경 표시를 감지해 파일 업로드와 카메라 입력 UI를 숨기며, 예제 사진만 허용합니다. Cloud에서 사용자 사진 입력을 다시 켜지 마세요. 개인 사진을 외부로 보내지 않는 요구사항과 양립하지 않습니다.

배포 절차는 [Streamlit Community Cloud 배포 안내](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)와 [앱 종속성 안내](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)를 참고하세요. 실제 배포는 별도 승인 후 진행합니다.

## 테스트

프로젝트 `.venv`에서 개발용 의존성을 설치하고 전체 테스트를 실행합니다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest
```
