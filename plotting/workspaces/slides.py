"""Render full and single-view workspace figures on exact 16:9 canvases."""
from plotting.paths import PLOTS_DIR
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
from plotting.workspaces.home_branch import plot_home_branch_workspaces


def arrange_slide(fig, rows, legend_ax, single=False):
    fig.set_layout_engine(None)
    fig.set_size_inches(32,18)
    # Four geometry columns with a narrow dedicated space for the arrows.
    columns=[(.018,.205),(.240,.205),(.495,.205),(.723,.265)]
    for row,group in enumerate(rows):
        geometry=group[:4]; arrow=group[4]
        bottom,height=(.27,.66) if single else (.715-row*.285,.225)
        for col,(ax,(left,width)) in enumerate(zip(geometry,columns)):
            ax.set_position([left,bottom,width,height])
            # Use the panel area for geometry rather than repeated explanatory text.
            ax.set_box_aspect(ax.get_box_aspect().copy(),zoom=1.10 if single else 1.02)
            title=['Drum inputs','Independent passive angles','Constrained passive angles',
                   'Hip orientation'][col]
            if col==3:
                title+=' | γ = 16.06° slice'
            ax.set_title(title,fontsize=16 if single else 13,fontweight='bold',pad=5)
            ax.tick_params(labelsize=13 if single else 10,pad=0)
            for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
                axis.label.set_fontsize(24 if single else 18)
                axis.labelpad=5
            if col==2:
                # Keep existing numerical bounds, but consolidate the repeated box.
                for text in list(ax.texts):
                    if text.get_text().startswith(('Best-fit plane:', 'θ₄, θ₅, θ₆:')):
                        text.remove()
                ax.set_title(title+'\nθ₄, θ₅, θ₆: −28.10° to +28.10° | RMS: 0.167°',
                             fontsize=14 if single else 10,fontweight='bold',pad=5)
                leg=ax.get_legend()
                if leg:
                    leg.remove()
                if single:
                    ax.legend(loc='lower center',bbox_to_anchor=(.5,-.10),
                              ncol=3,fontsize=9 if single else 7,
                              handlelength=1.5,columnspacing=.8,framealpha=.9)
            if col==3:
                leg=ax.get_legend()
                if leg: leg.remove()
                # Endpoint labels and slice remain on the geometry; put the
                # span in the title to avoid obscuring the enlarged object.
                ax.set_title(title+'\nFixed-γ segment: 34.05°',
                             fontsize=16 if single else 12,fontweight='bold',pad=5)
        arrow.set_position([.451,bottom,.036,height])
        for text in arrow.texts:
            if text.get_text():
                text.set_text('Impose\nrigidity\nconstraint')
                text.set_position((.5,.60)); text.set_fontsize(11 if single else 8)
        if not single:
            geometry[0].text2D(-.015,1.01,f'VIEW {row+1}',transform=geometry[0].transAxes,
                               fontsize=9,color='#526170',va='bottom')
    legend_ax.set_position([.015,.025,.97,.19 if single else .105])
    for text in legend_ax.texts:
        text.set_fontsize(15 if single else 12)
    for table in legend_ax.tables:
        for (r,c),cell in table.get_celld().items():
            cell.get_text().set_fontsize((16 if single else 12) if r>0 and c in (0,2,4)
                                        else (11 if single else 9))


def render_workspace_slides(reuse_samples=True):
    fig=plot_home_branch_workspaces(reuse_samples=reuse_samples)
    groups=[fig.axes[i:i+5] for i in (0,5,10)]
    legend_ax=fig.axes[-1]
    folder=PLOTS_DIR
    arrange_slide(fig,groups,legend_ax)
    # No tight bounding-box crop: both output files must remain exactly 16:9.
    fig.savefig(folder/'home_branch_workspaces.png',dpi=180)
    for group in groups[1:]:
        for ax in group: fig.delaxes(ax)
    for text in list(groups[0][0].texts):
        if text.get_text().startswith('VIEW '): text.remove()
    arrange_slide(fig,groups[:1],legend_ax,single=True)
    fig.savefig(folder/'home_branch_workspaces_top_row.png',dpi=180)
    plt.close(fig)
    print('Saved both 5760 x 3240 (16:9) workspace slides.')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recompute',action='store_true')
    args=parser.parse_args(argv)
    render_workspace_slides(reuse_samples=not args.recompute)


if __name__ == "__main__":
    main()
