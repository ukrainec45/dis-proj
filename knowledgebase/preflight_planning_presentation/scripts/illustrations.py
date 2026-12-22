"""Presentation diagrams and layers derived from archived inputs."""
from pathlib import Path
import sys, shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
D=Path(__file__).resolve().parents[1]
root=D.parents[1]
sys.path.insert(0,str(root))
from scripts.planning_core.graph import aligned_quality
F=D/'figures'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'text.color':'#183550','axes.titlecolor':'#183550'})
def save(fig,subpath):
    (F/subpath).parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(F/subpath,dpi=185,bbox_inches='tight',pad_inches=.09)
    plt.close(fig)
def flow(name,items,note):
    fig,ax=plt.subplots(figsize=(12,4.4))
    ax.set(xlim=(0,12),ylim=(0,4.4))
    ax.axis('off')
    for i,(title,detail) in enumerate(items):
        x=[2,6,10,10,6,2][i]
        y=3.48 if i<3 else 1.56
        color='#116B72' if i<3 else '#24568B'
        ax.add_patch(FancyBboxPatch((x-1.72,y-.72),3.44,1.44,boxstyle='round,pad=0.03,rounding_size=.08',fc='#f1f7f8' if i<3 else '#f2f6fa',ec=color,lw=1.15))
        ax.text(x,y+.36,str(i+1)+'   '+title,va='center',ha='center',color=color,weight='bold',size=12.5)
        ax.text(x,y-.16,detail,va='center',ha='center',size=11.5,linespacing=1.4)
        if i==5 and name!='planning':
            start,end=(x,y+.73),(x,3.48-.73)
        elif i==2:start,end=(x,y-.73),(x,1.56+.73)
        elif i<5:
            sign=1 if i<3 else -1
            start,end=(x+1.75*sign,y),(x+2.25*sign,y)
        else:continue
        ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='-|>',lw=1.6,color='#415c70'))
    ax.text(6,.27,note,va='center',ha='center',size=11.5,color='#7e421e')
    save(fig,'diagrams/'+name+'.png')
flow('planning',[('Підготовка даних','Зображення, висоти, вітер,\nобмеження та видимість'),('Граф переміщень','Допустимі переходи\nта їхня тривалість'),('Пошук маршрутів','A* або EMOA*\nна спільному графі'),('Прогноз похибки','Дрейф одометрії\nта корекції за картою'),('Вибір кандидата','Час руху, кількість прибуттів,\nнижня довірча межа'),('Повторна оцінка','Фіксований маршрут\nі дві вибірки дрейфу')],'Для методу I прогноз оновлюється під час розширення шляху. У методі T оцінюють уже вибраний маршрут.')
flow('gazebo',[('Кінематична модель','Зміна положення відповідно\nдо прискорення й швидкості'),('Вимірювання','Камера Gazebo, 10 Гц\nІнерціальна модель, 100 Гц'),('OpenVINS','Відносне переміщення\nза кадрами й вимірюваннями'),('Корекція за картою','CAMP → RoMa → PnP\nза розкладом кожні 10 с'),('Оцінка положення','Зовнішнє зміщення за\nприйнятою корекцією'),('Керування рухом','Розбіжність із планом\nзмінює прискорення')],'Втрата навігації у досліджених записах виникла після 5,1 с без візуального оновлення фільтра.')
flow('px4',[('Gazebo','Фізична модель БПС,\nдвигуни та середовище'),('Віртуальні сенсори','Кадри й інерціальні\nвимірювання під час руху'),('Зовнішня одометрія','OpenVINS і асинхронна\nкорекція за картою'),('Оцінювання у PX4','EKF2 отримує зовнішню\nодометрію через MAVLink'),('Завдання Offboard','Планове положення,\nшвидкість і курс'),('Автопілот PX4','Регулятори формують\nкоманди двигунам')],'Оцінка стану й завдання Offboard надходять до регуляторів. Еталонну траєкторію використовують для оцінювання.')
base=root/'results/preflight-5m-visibility-v2'
with np.load(base/'work/Pyatka/scene_edges.npz') as scene:
    quality=aligned_quality(scene,base/'inputs/Pyatka/rgb_image.tif')
    fig,axs=plt.subplots(1,3,figsize=(11.3,4.2))
    for ax,(a,title,cmap) in zip(axs,[(scene['dem_center_m'],'Висота, м','terrain'),(quality,'Інформативність Q','viridis'),(scene['visibility'][0],'Видимість V','Blues')]):
        im=ax.imshow(a,cmap=cmap,interpolation='nearest')
        ax.set_title(title,pad=10)
        ax.axis('off')
        fig.colorbar(im,ax=ax,shrink=.87)
    fig.text(.5,-.02,'Pyatka   ·   серія A   ·   53 × 41 клітинка по 50 м   ·   північ угорі',ha='center')
    save(fig,'maps/layers.png')
src=root/'results/vml/anyvisloc-audit-v1/scenes/Scene_05'
shutil.copyfile(src/'geometry-L05_0001.png',F/'diagrams/anyvisloc.png')
