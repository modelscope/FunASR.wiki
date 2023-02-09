### conda环境安装
```
wget https://repo.continuum.io/miniconda/Miniconda3-latest-Linux-x86_64.sh 
sh Miniconda3-latest-Linux-x86_64.sh 
source ~/.bashrc
conda create -n funasr python=3.7 #推荐python3.7
conda activate funasr
```
更多conda安装细节参考[https://docs.conda.io/en/latest/miniconda.html](https://docs.conda.io/en/latest/miniconda.html)
### pytorch安装(version >= 1.7.0)
```
pip3 install torch torchvision torchaudio
```
更多cuda版本对应的pytorch安装命令，请参考 [https://pytorch.org/get-started/locally](https://pytorch.org/get-started/locally)
### modelscope安装
```
pip config set global.index-url https://mirror.sjtu.edu.cn/pypi/web/simple #推荐使用上交pip源
pip install "modelscope[audio_asr]" -f https://modelscope.oss-cn-beijing.aliyuncs.com/releases/repo.html
```
### funasr代码下载、安装
```
git clone https://github.com/alibaba-damo-academy/FunASR.git && cd FunASR
pip install --editable ./
```
