colour_scale = "plasma"

from PIL import Image, ImageOps
import plotly.graph_objects as go
import numpy as np
import io


def plot_mesh_with_points_go(mesh, z, title='', camera=None):
    mesh_plot = go.Mesh3d(
        x=mesh.vertices[:, 0],
        y=mesh.vertices[:, 1],
        z=mesh.vertices[:, 2],
        i=mesh.faces[:, 0],
        j=mesh.faces[:, 1],
        k=mesh.faces[:, 2],
        intensity=z,  # Apply values directly to vertices
        intensitymode='vertex',  # Smoothly interpolate across faces
        colorscale=colour_scale,
        showscale=False,
        lighting=dict(
            ambient=0.75,
            diffuse=0.8,
            roughness=0.2
        )
    )

    layout = go.Layout(
        scene=dict(
            xaxis=dict(title='X', showbackground=False, showgrid=False, zeroline=False, visible=False),
            yaxis=dict(title='Y', showbackground=False, showgrid=False, zeroline=False, visible=False),
            zaxis=dict(title='Z', showbackground=False, showgrid=False, zeroline=False, visible=False),
            aspectmode='data'
        ),
        title=title,
        showlegend=False,
        autosize=False,
        width=1000,
        height=1000,
    )

    fig = go.Figure(data=[mesh_plot], layout=layout)

    fig.update_layout(
        margin={'t': 0, 'l': 0, 'b': 0, 'r': 0}
    )

    if camera is not None:
        fig.update_layout(scene_camera=camera)

    return fig


def plot_mesh_with_faces_go(mesh, z, title='', camera=None, nan_colour='lightgrey', show_scale=False,
                            colourscale=colour_scale):
    z = np.asarray(z, dtype=float)
    nan_mask = np.isnan(z)
    lighting = dict(ambient=0.75, diffuse=0.8, roughness=0.2)

    def _mesh_trace(faces, **kwargs):
        return go.Mesh3d(
            x=mesh.vertices[:, 0], y=mesh.vertices[:, 1], z=mesh.vertices[:, 2],
            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
            lighting=lighting, showscale=show_scale, **kwargs
        )

    traces = []
    if (~nan_mask).any():
        traces.append(_mesh_trace(
            mesh.faces[~nan_mask],
            intensity=z[~nan_mask], intensitymode='cell',
            colorscale=colourscale,
            colorbar=dict(len=0.5),
            cmin=np.nanmin(z), cmax=np.nanmax(z),
        ))
    if nan_mask.any():
        traces.append(_mesh_trace(mesh.faces[nan_mask], color=nan_colour))

    layout = go.Layout(
        scene=dict(
            xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
            aspectmode='data',
        ),
        title=title, showlegend=False, autosize=False,
        width=1000, height=1000,
        margin=dict(t=0, l=0, b=0, r=0)
    )

    fig = go.Figure(data=traces, layout=layout)
    if camera is not None:
        fig.update_layout(scene_camera=camera)
    return fig


def plot_mesh_edges_go(mesh, edge_values, title='', camera=None, offset=1e-3):
    """
    Renders a background neutral mesh with color-coded edges.

    mesh: trimesh (or similar) object with mesh.edges and mesh.vertices
    edge_values: 1D array/list with length equal to mesh.edges.shape[0]
    offset: push edge vertices outward along normals to prevent z-fighting
    """
    # 1. Neutral Base Mesh
    base_mesh = go.Mesh3d(
        x=mesh.vertices[:, 0],
        y=mesh.vertices[:, 1],
        z=mesh.vertices[:, 2],
        i=mesh.faces[:, 0],
        j=mesh.faces[:, 1],
        k=mesh.faces[:, 2],
        color='rgb(220, 220, 220)',
        opacity=0.9,
        flatshading=True
    )

    # 2. Offset vertices slightly to clear depth-buffer collisions
    if hasattr(mesh, 'vertex_normals'):
        vertices = mesh.vertices + (mesh.vertex_normals * offset)
    else:
        vertices = mesh.vertices

    # 3. Build line segments for Scatter3d
    # To assign color per segment, repeat end coordinates with None separators
    edges = mesh.edges_unique  # Shape: (N_edges, 2)

    x_coords, y_coords, z_coords = [], [], []
    line_colors = []

    for idx, (v1, v2) in enumerate(edges):
        val = edge_values[idx]
        p1, p2 = vertices[v1], vertices[v2]

        # Add segment p1 -> p2 -> None
        x_coords.extend([p1[0], p2[0], None])
        y_coords.extend([p1[1], p2[1], None])
        z_coords.extend([p1[2], p2[2], None])

        # Duplicate value for both vertices of the line segment
        line_colors.extend([val, val, val])

    edge_plot = go.Scatter3d(
        x=x_coords,
        y=y_coords,
        z=z_coords,
        mode='lines',
        line=dict(
            width=6,
            color=line_colors,
            colorscale=colour_scale,
            colorbar=dict(title='Edge Value'),
            showscale=False
        )
    )

    layout = go.Layout(
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode='data'
        ),
        title=title,
        showlegend=False,
        width=1000,
        height=1000,
        margin=dict(t=0, l=0, b=0, r=0)
    )

    fig = go.Figure(data=[base_mesh, edge_plot], layout=layout)
    if camera is not None:
        fig.update_layout(scene_camera=camera)

    return fig


def plot_mesh_with_vecs_go(mesh, vecs, vec_pos=None, title='', scale=5, camera=None, cb=False):
    if vec_pos is None:
        vec_pos = mesh.vertices
    mesh_plot = go.Mesh3d(
        x=mesh.vertices[:, 0],
        y=mesh.vertices[:, 1],
        z=mesh.vertices[:, 2],
        i=mesh.faces[:, 0],
        j=mesh.faces[:, 1],
        k=mesh.faces[:, 2],
        color='rgba(210,210,210,1.0)',
        # opacity=0.75,
    )

    normal_cones = go.Cone(
        x=vec_pos[:, 0],
        y=vec_pos[:, 1],
        z=vec_pos[:, 2],
        u=vecs[:, 0],
        v=vecs[:, 1],
        w=vecs[:, 2],
        sizemode="scaled",
        sizeref=scale,
        anchor="tail",
        showscale=False,
        colorscale=colour_scale
    )

    layout = go.Layout(
        scene=dict(
            xaxis=dict(title='X', showbackground=False, showgrid=False, zeroline=False, visible=False),
            yaxis=dict(title='Y', showbackground=False, showgrid=False, zeroline=False, visible=False),
            zaxis=dict(title='Z', showbackground=False, showgrid=False, zeroline=False, visible=False),
            aspectmode='data'
        ),
        title=title,
        showlegend=False,
        autosize=False,
        width=1000,
        height=1000,
    )

    fig = go.Figure(data=[mesh_plot, normal_cones], layout=layout)

    fig.update_layout(
        margin={'t': 0, 'l': 0, 'b': 0, 'r': 0}
    )

    if camera is not None:
        fig.update_layout(scene_camera=camera)

    return fig


def _render_cropped(fig, scale=4):
    """Render a figure with transparent background, cropped to its content."""
    fig = go.Figure(fig)
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    img = Image.open(io.BytesIO(fig.to_image(format='png', scale=scale))).convert('RGBA')
    bbox = img.getchannel('A').getbbox()
    return img.crop(bbox) if bbox is not None else img


def _colourbar_fig(colorscale, cmin, cmax, height, title='', length=0.8,
                   thickness=25, font_size=18, tickformat=None):
    """A figure containing only a vertical colourbar."""
    fig = go.Figure(go.Scatter(
        x=[0, 0], y=[0, 0], mode='markers', hoverinfo='skip',
        marker=dict(
            color=[cmin, cmax], colorscale=colorscale, cmin=cmin, cmax=cmax,
            opacity=0, showscale=True,
            colorbar=dict(
                x=0, xanchor='left', len=length, thickness=thickness,
                outlinewidth=0, tickformat=tickformat,
                tickfont=dict(size=font_size),
                title=dict(text=title, side='right', font=dict(size=font_size)),
            ),
        ),
    ))
    fig.update_layout(width=400, height=height, showlegend=False,
                      margin=dict(l=0, r=0, t=0, b=0),
                      xaxis=dict(visible=False), yaxis=dict(visible=False))
    return fig


def save_fig_png(fig, path, scale=4, pad=20, background='white',
                 colourbar=False, cbar_title='', cbar_len=0.8, cbar_gap=40,
                 cbar_font_size=12, cbar_tickformat=None, cmin=None, cmax=None):
    """Save a plotly mesh figure as a tightly cropped high-res PNG,
    optionally with a colourbar placed a fixed distance from the mesh.

    cbar_gap and cbar_font_size are in plot pixels (multiplied by `scale`).
    """
    img = _render_cropped(fig, scale)

    if colourbar:
        tr = next(t for t in fig.data if getattr(t, 'intensity', None) is not None)
        vals = np.asarray(tr.intensity, dtype=float)
        cmin = cmin if cmin is not None else (tr.cmin if tr.cmin is not None else np.nanmin(vals))
        cmax = cmax if cmax is not None else (tr.cmax if tr.cmax is not None else np.nanmax(vals))

        cbar_fig = _colourbar_fig(tr.colorscale, cmin, cmax,
                                  height=round(img.height / scale), title=cbar_title,
                                  length=cbar_len, font_size=cbar_font_size,
                                  tickformat=cbar_tickformat)
        cbar = _render_cropped(cbar_fig, scale)

        gap = cbar_gap * scale
        W, H = img.width + gap + cbar.width, max(img.height, cbar.height)
        canvas = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        canvas.paste(img, (0, (H - img.height) // 2))
        canvas.paste(cbar, (img.width + gap, (H - cbar.height) // 2))
        img = canvas

    img = ImageOps.expand(img, border=pad, fill=(0, 0, 0, 0))

    if background is not None:
        bg = Image.new('RGBA', img.size, background)
        img = Image.alpha_composite(bg, img).convert('RGB')

    img.save(path, dpi=(300, 300))
