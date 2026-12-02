"""Four self-contained equations with fully substituted algebraic roots."""
from plotting.paths import REPOSITORY_ROOT
import matplotlib.pyplot as plt
from plotting.equations.exact_hip import verify


def root_rows():
    A=r'(1+x^2-y^2-z^2)'
    E=r'(1-x^2+y^2-z^2)'
    def trig(fn,i,phase):
        return rf'\{fn}\!\left(\frac{{\pi}}{{180}}(\mathbf{{\theta}}_{i}+{phase})\right)'
    c1,s1=trig('cos',1,300),trig('sin',1,300)
    c2,s2=trig('cos',2,180),trig('sin',2,180)
    c3,s3=trig('cos',3,60),trig('sin',3,60)
    return [c1+rf'[\sqrt{{3}}{A}+2(xy-z)]',
            '+'+s1+rf'[2\sqrt{{3}}(xy+z)+{E}]-2\sqrt{{3}}(xz-y)-2(yz+x)',
            '-2'+c2+r'(xy-z)-'+s2+E+r'+2(yz+x)',
            c3+rf'[-\sqrt{{3}}{A}+2(xy-z)]',
            '+'+s3+rf'[-2\sqrt{{3}}(xy+z)+{E}]+2\sqrt{{3}}(xz-y)-2(yz+x)']


def panel(ax,kind):
    ax.axis('off'); ax.set(xlim=(0,1),ylim=(0,1))
    def eq(x,y,s,size=25,ha='center'):
        ax.text(x,y,'$'+s+'$',ha=ha,va='center',fontsize=size,color='#132b40')
    args=r'(\mathbf{\theta}_1,\mathbf{\theta}_2,\mathbf{\theta}_3)'
    den='1+x^2+y^2+z^2'
    if kind=='g_hip':
        eq(.17,.78,r'\mathbf{g}_{\mathbf{hip}}'+args+'=',29)
        num=[[r'1+x^2-y^2-z^2',r'2(xy-z)',r'2(xz+y)'],
             [r'2(xy+z)',r'1-x^2+y^2-z^2',r'2(yz-x)'],
             [r'2(xz-y)',r'2(yz+x)',r'1-x^2-y^2+z^2']]
        for i,y in enumerate((.91,.82,.73)):
            for j,x in enumerate((.425,.60,.775)):
                eq(x,y,rf'\frac{{{num[i][j]}}}{{{den}}}',26)
            eq(.92,y,'243.175' if i==2 else '0',25)
        for x,s in zip((.425,.60,.775,.92),('0','0','0','1')): eq(x,.64,s)
        for x,d in ((.33,.01),(.985,-.01)):
            ax.plot([x+d,x,x,x+d],[.97,.97,.595,.595],lw=2.5,color='#132b40')
    else:
        expr={
            'alpha':r'2(yz+x),\,1-x^2-y^2+z^2',
            'beta':r'2(y-xz),\,\sqrt{(1+x^2-y^2-z^2)^2+4(xy+z)^2}',
            'gamma':r'2(xy+z),\,1+x^2-y^2-z^2'}[kind]
        eq(.5,.80,rf'\mathbf{{\{kind}}}'+args+rf'=\frac{{180}}{{\pi}}\operatorname{{atan2}}\!\left({expr}\right)',31)
    # This is the evaluation condition of the same equation, not a separate
    # definition: Root follows the real zero continuously along the input ray.
    eq(.025,.48,r'|_{(x,y,z)=}',27,ha='left')
    eq(.265,.48,r'\operatorname{Root}^{\mathbb{R},\,\mathrm{continuous}}_{(x,y,z):\,(0,0,0)\ ;\ '
       r'(\theta_1,\theta_2,\theta_3):\,(0,0,0)\to(\mathbf{\theta}_1,\mathbf{\theta}_2,\mathbf{\theta}_3)}',23)
    # Each vector component is set to zero by the Root operator. Long first
    # and third components wrap onto two lines inside one common bracket.
    for y,row in zip((.49,.405,.30,.195,.11),root_rows()):
        eq(.41,y,row,20,ha='left')
    # Delimit the two wrapped polynomial components so the vector has three
    # entries, rather than appearing to contain five independent equations.
    for top,bottom in ((.535,.365),(.24,.065)):
        for x,d in ((.405,.003),(.987,-.003)):
            ax.plot([x+d,x,x,x+d],[top,top,bottom,bottom],lw=1,color='#132b40')
    for x,d in ((.398,.006),(.994,-.006)):
        ax.plot([x+d,x,x,x+d],[.55,.55,.06,.06],lw=2,color='#132b40')


def render():
    print(verify())
    folder=REPOSITORY_ROOT/'matrix equations'
    kinds=('g_hip','alpha','beta','gamma')
    for kind in kinds:
        fig=plt.figure(figsize=(33,14),facecolor='white')
        panel(fig.add_axes([.015,.015,.97,.97]),kind)
        fig.savefig(folder/f'{kind}_standalone.png',dpi=160)
        plt.close(fig)
    fig=plt.figure(figsize=(33,56),facecolor='white')
    for i,kind in enumerate(kinds):
        panel(fig.add_axes([.015,1-(i+1)*.25+.004,.97,.242]),kind)
    output=folder/'standalone_hip_pose_and_euler_angles.png'
    fig.savefig(output,dpi=160); plt.close(fig)
    print(output)


if __name__=='__main__': render()

