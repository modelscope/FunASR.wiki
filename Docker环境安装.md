### docker安装
* 不同平台docker安装详见 https://docs.docker.com/desktop/
### funasr镜像
* CPU镜像：
> lyblsgo/funasr:0.1.7-torch1.13.1-py3.7-ubuntu20.04
* GPU镜像：
> lyblsgo/funasr:0.1.7-torch1.13.1-cu116-py3.7-ubuntu20.04
* 镜像拉取
> docker pull lyblsgo/funasr:0.1.7-torch1.13.1-py3.7-ubuntu20.04
* 运行docker镜像
> docker run -it lyblsgo/funasr:0.1.7-torch1.13.1-py3.7-ubuntu20.04 /bin/bash

### modelsocpe镜像
* CPU环境镜像：
registry.cn-hangzhou.aliyuncs.com/modelscope-repo/modelscope:ubuntu20.04-py37-torch1.11.0-tf1.15.5-1.2.0

* GPU环境镜像：
registry.cn-hangzhou.aliyuncs.com/modelscope-repo/modelscope:ubuntu20.04-cuda11.3.0-py37-torch1.11.0-tf1.15.5-1.2.0