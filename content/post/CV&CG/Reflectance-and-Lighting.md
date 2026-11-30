---
title: "Reflectance and Lighting"
description: "我说学光影得先学CG有没有懂的"
date: 2026-11-26T14:12:14+08:00
lastmod: 2026-11-26T14:12:14+08:00
draft: false

categories:
  - CV&CG
tags:
  - Algorithm
  - Linear Algebra
  - Heuristic

toc: true
math: true
mermaid: true
cover: https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1795933588064_e09c115d4a6a84d3d25d16a2cac56639.png
---

<!--more-->





## 零、写在前面

没有精力去深挖细节了，大概了解下原理罢（



## 一、成像与渲染方程

![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1795944207474_image.png)

想象你盯着桌上的一只梨子看，它表面某一点的亮度，完全取决于三个要素：

* **光照（Lighting）**：光从哪来、有多强
* **材质/反射率（Material / Reflectance）**：它是粗糙的陶土还是反光的不锈钢
* **局部几何形状（Local Shape）**：主要是这一小块表面的朝向，即**法向量 $\mathbf{n}$**

光线打到物体表面其实会发生反射、折射、散射、吸收等多种复杂现象，我们这里只聚焦于**反射（Reflectance）**。

### 1.1 BRDF

怎么用数学精确刻画“不锈钢茶壶”和“生锈铁茶壶”的区别？

图形学和视觉领域最核心的武器是 **双向反射分布函数（BRDF, Bi-directional Reflectance Distribution Function）**，记作 $\rho(\omega_o, \omega_i)$。

你可以把它理解成一个**光能分配器**：在以表面法向 $\mathbf{n}$ 为 $z$ 轴的局部坐标系里，当你从入射方向 $\omega_i$ 射来一束光，BRDF 告诉你，有多少比例的能量会被分配到出射（观察）方向 $\omega_o$ 上。固定入射光方向 $\omega_i$，把每个出射方向 $\omega_o$ 上的反射强度画成箭头长度，就会形成一个 3D“气球（波瓣）”——入射角变化时，这个“气球”的形状和朝向也会跟着变。

> **关键边界（局部假设 Local Assumption）**：标准 BRDF 假设光“从哪进就从哪出”，出射光只取决于该点自己收到的光。因此它忽略了半透明材质的次表面散射（如大理石、人类皮肤）、荧光效应，我们这里也暂时忽略物体间的互相反光（Inter-reflection）和投射阴影（Cast shadow）。

### 1.2 渲染方程（The Rendering Equation）

有了 BRDF，我们就能一步步写出整个图形学的基石——**渲染方程**：

1. **单个点光源**：反射亮度 = 材质反射率 $\times$ 入射光强 $\times$ 入射角余弦衰减。

$$L_o(\omega_o) = \rho_{bd}(\omega_o, \omega_i) \, L_i(\omega_i) \cos\theta_i$$

*为什么乘 $\cos\theta_i$？* 想想手电筒：垂直照在墙上（$\theta_i=0^\circ, \cos\theta_i=1$）光斑集中最亮；斜着照（$\theta_i$ 变大）光斑被拉长摊薄，单位面积分到的能量就变弱了。

2. **多个点光源**：把所有光源的贡献直接相加。

$$L_o(\omega_o) = \sum_i \rho_{bd}(\omega_o, \omega_i) \, L_i(\omega_i) \cos\theta_i$$


3. **真实世界的连续环境光**：把求和换成对整个上半球方向 $\Omega$ 的积分。

$$L_o(\omega_o) = \int_{\Omega} \rho_{bd}(\omega_o, \omega_i) \, L_i(\omega_i) \cos\theta_i \, d\omega_i$$



### 1.3 图形学 vs. 计算机视觉

理解了渲染方程，你也就瞬间看穿了计算机图形学（CG）和计算机视觉（CV）的关系：

* **计算机图形学（正向渲染）**：已知 **形状 + 光照 + 材质** $\longrightarrow$ 算出 **图像像素值**


* **计算机视觉（辐射图像分析）**：已知 **图像像素值** $\longrightarrow$ 反推 **形状、光照或材质**



三个未知数只靠一张图肯定解不出来，所以视觉里通常先做简化假设（单点光源、无互反射/阴影、简化 BRDF），然后采取“固定其中两个，专门求解第三个”的策略。





## 二、材质数学：从漫反射、高光到微表面理论

现实世界的反射通常被拆成两种截然不同的成分：

| 特性           | 漫反射（Diffuse Reflection）       | 镜面反射（Specular Reflection）                            |
| -------------- | ---------------------------------- | ---------------------------------------------------------- |
| **典型材质**   | 哑光表面（如白墙、粉笔、陶土）     | 光滑表面（如镜子、金属、瓷器、塑料）                       |
| **视角依赖性** | **各向同性**：从任何角度看都一样亮 | **强视角依赖**：换个角度看高光会跑                         |
| **反射光颜色** | 与**物体自身颜色**一致             | 与**光源颜色**一致（比如白光照在红苹果上，高光点是白色的） |
| **偏振特性**   | 非偏振光（Unpolarized）            | 保持与光源相同的偏振状态                                   |

 

这里介绍由浅入深的三大模型：

### 2.1 Lambert 漫反射模型（最经典的哑光模型）

![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1795945666190_image.png)

假设表面极其粗糙，光线打上来后被完全均匀地弹向四面八方，即 BRDF 是一个常数 $\rho(\omega_o, \omega_i) = \rho_0$。代入渲染方程，直接得到计算机视觉中出镜率最高的公式：


$$L_o = L_i \rho_0 \cos\theta_i = L_i \rho_0 (\mathbf{n} \cdot \mathbf{l})$$


其中 $\mathbf{n}$ 是单位表面法向量，$\mathbf{l}$ 是指向光源的单位向量。

* **核心特点**：公式里**根本没有视线方向 $\mathbf{v}$**，这意味着不管相机绕着物体怎么转，同一个三维点在多张照片里的亮度都保持不变（这就是多视图立体匹配中“光度一致性”的理论根基）。它的 3D 反射分布是一个完美的半球。

![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1795945743247_image.png)



### 2.2 Phong 镜面反射模型（最经典的高光经验模型）

>   没想到在 CV 课里面也能看到 Phong 模型，梦回 Games 101

对于有高光的表面，光线主要集中在理想镜面反射方向 $\mathbf{r}$ 附近，几何上 $\mathbf{r}$ 是入射光 $\mathbf{l}$ 关于法向 $\mathbf{n}$ 的对称向量：$\mathbf{r} = 2(\mathbf{n} \cdot \mathbf{l})\mathbf{n} - \mathbf{l}$。

```text
         光源 l      法向 n       反射方向 r
            \          ^          /   .---.   <-- 高光波瓣 (v·r)^n
             \   θi    |    θi   /  /       \     视线 v 越靠近 r 越亮
              \        |        /  /  v      \
   ============*=======*=======*==============  物体表面

```

![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1795945917457_image.png)

当你的视线方向 $\mathbf{v}$ 偏离 $\mathbf{r}$ 时，亮度按夹角余弦的 $n$ 次方快速衰减：


$$L_o = L_i (\mathbf{v} \cdot \mathbf{r})^n$$

* **光泽度指数 $n$（Shininess）的作用**：控制高光光斑的胖瘦。$n$ 越小（如 $n=3$），$\cos^n\sigma$ 曲线越宽，高光散成一大片（像磨砂塑料）；$n$ 越大（如 $n=200$），曲线变成一根极细的针，高光缩成一个耀眼的小圆点（像抛光钢球）。


* **混合模型与局限**：实际常用线性组合 $L_o = k_d(\mathbf{n}\cdot\mathbf{l}) + k_s(\mathbf{v}\cdot\mathbf{r})^n$ 来同时模拟漫反射底色与高光。注意 Phong 是一个**纯经验模型，并不符合物理规律**。



### 2.3 微表面理论（Microfacet Theory）：走向物理真实

想渲染出电影级逼真的拉丝金属、粗陶（如 Oren-Nayar、Cook-Torrance、Ward 模型），就需要**微表面理论**。它把看似平滑的宏观表面，在微观尺度下想象成由无数极其微小的斜坡面片（Microfacets）拼成（小到肉眼看不见，但大到不产生光的衍射干涉）。

决定宏观材质质感的核心只有两点：

* **单个微面片怎么反光**：假设每个小面片是完美小镜子，推出的是高光模型 **Cook-Torrance**；假设每个小面片是完美漫反射面，推出的是粗糙漫反射模型 **Oren-Nayar**。


* **微面片朝向的统计分布（NDF）**：比如法向分布符合高斯分布，分布越集中说明表面越平整光滑。

![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1795946088967_image.png)

用不锈钢锅底的拉丝金属（微小的 V 型凹槽）举个例子：微观凹槽不仅决定了反射方向，还会带来**自遮挡阴影（Shadowing，光进不去）**、**视角遮挡（Masking，反射光出不来）**以及槽壁间的**微互反射（Inter-reflection）**，从而造就了金属独特的环形光泽。





## 三、逆向采集材质、形状与光照

### 3.1 采集材质（BRDF Capture）—— 已知形状 + 光照 $\rightarrow$ 求 BRDF

* **朴素做法**：在暗室（避免白墙反光干扰）里放一块**平板材质样本**，精确标定相机和光源，然后不断移动光源和相机，把所有入射角和出射角组合全拍一遍。但四个角度自由度 $(\theta_i, \phi_i, \theta_o, \phi_o)$ 测下来工作量堪称噩梦。


* **加速妙招**：把材质做成一个**均匀球体**。因为一个球面天生包含了朝向四面八方的所有法向量 $\mathbf{n}$，相机咔嚓拍一张照片，就能一次性采到成千上万个不同角度的反射样本（著名的 **MERL 材质库**就是这样扫描了 100 多种真实材质球）。


* **存储与表达的权衡**：
* *查表法（Tabulated BRDF）*：直接存成巨大的 4D 查找表 $\rho(\theta_i, \phi_i, \theta_o, \phi_o)$，渲染极真实，但数据庞大且**无法手动编辑**。


* *解析模型拟合法*：把测得的数据去拟合 Phong 或 Cook-Torrance 等公式参数。好处是能降噪、方便美术师调参，坏处是受限于模型表达能力、非线性优化极难（依赖初值），且误差函数容易被数值极大的高光区域带偏。





### 3.2：采集形状（光度立体 Photometric Stereo）—— 已知材质 + 光照 $\rightarrow$ 求形状

这是本节的重头戏（也是你 **Homework 1** 的主角）！目标是用一台**固定不动的相机**，在暗室里依次打开**不同方向的平行光**拍摄多张照片，从而把物体的精细 3D 表面重建出来。

#### 第一步：线性方程解出反照率 $\rho$ 和法向 $\mathbf{n}$

假设物体满足 Lambert 模型、相机是正交投影（所有像素视线 $\mathbf{v}$ 相同）、光源是已知的远距离平行光（方向 $\mathbf{l}_1, \mathbf{l}_2, \mathbf{l}_3$）。对于画面中的**某一个像素**，3 盏灯依次照亮它，我们测到 3 个亮度值 $I_1, I_2, I_3$：


$$\begin{pmatrix} I_1 \\ I_2 \\ I_3 \end{pmatrix} = \begin{pmatrix} \mathbf{l}_1^T \\ \mathbf{l}_2^T \\ \mathbf{l}_3^T \end{pmatrix} (\rho \mathbf{n}) \quad \Longleftrightarrow \quad \mathbf{I} = \mathbf{L}\mathbf{b}$$


这里藏着一个非常漂亮的代换：令 $\mathbf{b} = \rho\mathbf{n}$（把标量反照率 $\rho$ 和单位法向量 $\mathbf{n}$ 打包成一个 3 维向量 $\mathbf{b}$）！

* 只要三盏灯的方向不共面，矩阵 $\mathbf{L}$ 就可逆，直接解出 $\mathbf{b} = \mathbf{L}^{-1}\mathbf{I}$（如果有超过 3 盏灯，就用最小二乘 $\mathbf{b} = (\mathbf{L}^T\mathbf{L})^{-1}\mathbf{L}^T\mathbf{I}$）。


* 接着拆包：因为 $\mathbf{n}$ 是单位向量（$\Vert{}\mathbf{n}\Vert{}=1$），所以向量 $\mathbf{b}$ 的长度就是该点的本征颜色/反照率 $\rho = \Vert{}\mathbf{b}\Vert{}$，把 $\mathbf{b}$ 归一化就得到了法向量 $\mathbf{n} = \frac{1}{\rho}\mathbf{b}$。

![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1795946606420_image.png)



#### 工程难题：怎么处理阴影？

当光线从物体背面照过来时（$\mathbf{n} \cdot \mathbf{l} < 0$），该点落在“自身阴影（Attached shadow）”里，实际像素值是 $0$ 而不是负数，真实物理公式应该是非线性的 $I = \max(0, \rho \mathbf{n} \cdot \mathbf{l})$。直接解非线性方程很麻烦，课件给出了一个极其机智的工程招数：**多拍几盏灯（比如 $K$ 盏分布很广的灯），对每个像素把这 $K$ 个亮度从小到大排序，直接扔掉最暗的 20% 观测值**，剩下的基本都没被阴影污染，照常代入线性方程求解即可！

#### 第二步：从法向图恢复 3D 高度 $Z(x, y)$（法向积分）

现在我们知道了每个像素的法向量 $\mathbf{n} = (n_1, n_2, n_3)^T$，怎么把它变成真正的 3D 表面高度 $Z(x, y)$？

由微积分可知，曲面 $(x, y, Z(x, y))$ 的法向量与偏导数（斜率）$Z_x = \frac{\partial Z}{\partial x}, Z_y = \frac{\partial Z}{\partial y}$ 满足：


$$\mathbf{n}(x, y) = \frac{1}{\sqrt{Z_x^2 + Z_y^2 + 1}}\begin{pmatrix} -Z_x \\ -Z_y \\ 1 \end{pmatrix} \quad \Longrightarrow \quad Z_x = -\frac{n_1}{n_3}, \quad Z_y = -\frac{n_2}{n_3}$$

接下来有两种恢复高度的思路，结果天差地别：

* **方法一（沿路径直接积分）—— 现实中一定会失败**
沿着某条折线把斜率一路累加：$Z(x,y) = \int_0^x Z_x ds + \int_0^y Z_y dt + c$。
*为什么不行？* 一个真实的连续曲面必须满足“混合二阶偏导相等”（$\frac{\partial Z_x}{\partial y} = \frac{\partial Z_y}{\partial x}$），通俗说就是“先往右走一步再往上走一步”和“先往上走一步再往右走一步”，到达的高度必须一样。但真实估计出的法向有噪声，导致误差越积越歪，绕一圈回来高度对不上了——就像课件里放的那幅埃舍尔（Escher）“不可能的无限楼梯”一样，局部每级台阶都在向上，整体却拼不出合理的 3D 高度。


* **方法二（全局稀疏线性优化）—— 真正好用的正解**
不要沿着单一路径硬累加，而是利用**切向量垂直于法向量**的几何约束：
在像素 $(x, y)$ 处，向右和向上的两个切向量分别是 $\mathbf{v}_1 = (1, 0, Z(x+1,y)-Z(x,y))$ 和 $\mathbf{v}_2 = (0, 1, Z(x,y+1)-Z(x,y))$。令 $\mathbf{n} \cdot \mathbf{v}_1 = 0$ 和 $\mathbf{n} \cdot \mathbf{v}_2 = 0$，每个像素都会贡献两个关于高度 $Z$ 的线性方程：



$$n_3 \big(Z(x+1, y) - Z(x, y)\big) = -n_1$$


$$n_3 \big(Z(x, y+1) - Z(x, y)\big) = -n_2$$



把整张图所有像素的方程拼成一个**大型稀疏线性方程组**，用最小二乘（如共轭梯度法 Conjugate Gradient）全局一次性求解，就能把噪声均匀平摊掉，完美重建出圆润的 3D 曲面。



### 3.3：采集光照（Capturing Lighting）—— 已知形状 + 材质 $\rightarrow$ 求光照

最后一种玩法：放一个不锈钢镜面球（Mirror Sphere / Light Probe）到场景里！它的形状（完美球体）和材质（理想镜面）全都是已知的。

* **应用 A：标定单盏平行光方向（给光度立体提供矩阵 $\mathbf{L}$）**
在拍光度立体素材时，旁边顺手摆个亮晶晶的钢球，照片上钢球表面**最亮的高光白点**就能直接算出光源方向 $\mathbf{l}$。在正交相机下，视线方向恒为 $\mathbf{v} = (0, 0, 1)$，理想镜面只在反射方向 $\mathbf{r} = \mathbf{v}$ 时把光源弹进相机，因此只要算出高光点的球面法向 $\mathbf{n}$，套用镜面反射公式就能求出光源方向：



$$\mathbf{l} = 2(\mathbf{n} \cdot \mathbf{r})\mathbf{n} - \mathbf{r}$$


* **应用 B：采集 360° 全景环境光与基于图像的照明（IBL）**
对镜面球上的**每一个像素**都反向追踪光线，就能把球面反射的整个世界展开成一张经纬度全景图（Equirectangular Map）。


* **为什么必须结合上一节课的 HDR？** 因为真实世界里的太阳、灯泡亮度是普通桌椅的几千上万倍，如果用普通 8-bit 拍照，镜面球里的光源全过曝成 255，拿它去照亮虚拟物体时阴影会软绵绵的毫无立体感；只有用 **HDR 拍摄镜面球**，才能记录下真实物理量级的全景光能。


* **震撼的应用效果**：把这张 HDR 环境光贴图包裹成一个巨大的虚拟发光穹顶，用来照亮计算机生成的 3D 模型（即 Image-Based Lighting）。这正是《终结者 2》里液态金属机器人完美倒映直升机舱环境、以及现代 AR 把虚拟龙/茶壶毫无违和感地“放”在真实办公桌上的核心秘诀。![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1795946679698_image.png)

