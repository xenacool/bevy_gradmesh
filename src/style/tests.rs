use super::*;

#[cfg(test)]
mod conversion_tests {
    use super::*;
    use crate::material::{GradMeshUniformBuffer, Vec4, presets};

    #[test]
    fn a_style_converts_to_the_uniforms_of_the_matching_preset() {
        let colour = Color::srgb(0.2, 0.4, 0.6);
        let opaque = GradMeshUniformBuffer::from(&Style::opaque(colour));
        let preset = presets::opaque(0.2, 0.4, 0.6);
        assert_eq!(opaque.color, preset.color);
        assert_eq!(opaque.flags, preset.flags);

        let radial = GradMeshUniformBuffer::from(&Style::dual_radial(
            Color::srgb(0.1, 0.2, 0.3),
            Color::srgb(0.9, 0.8, 0.7),
        ));
        assert_eq!(radial.flags.x, 2.0, "dual radial colour mode");
        assert_eq!(radial.secondary_color, Vec4::new(0.9, 0.8, 0.7, 1.0));
    }

    #[test]
    fn the_conversion_is_build_uniforms() {
        let style = Style::dual_directional(Color::srgb(1.0, 0.0, 0.0), Color::WHITE, Vec3::X)
            .with_dash(Dash::fixed(6, 0.3));
        let converted = GradMeshUniformBuffer::from(&style);
        let built = style.build_uniforms();
        assert_eq!(converted.color, built.color);
        assert_eq!(converted.direction, built.direction);
        assert_eq!(converted.flags, built.flags);
        assert_eq!(converted.dash, built.dash);
    }

    #[cfg(feature = "pbr")]
    #[test]
    fn a_style_converts_to_the_pbr_material_it_builds() {
        let style = Style::transparent(Color::srgba(0.3, 0.6, 0.9, 0.5));
        let material = GradMeshMaterial::from(&style);
        let built = style.build();
        assert_eq!(material.extension.uniforms.color, built.extension.uniforms.color);
        assert_eq!(material.base.alpha_mode, built.base.alpha_mode);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opaque_style_has_single_color_mode() {
        let style = Style::opaque(Color::srgb(1.0, 0.0, 0.0));
        assert_eq!(style.color_mode, ColorMode::Single);
        assert_eq!(style.blend_mode, BlendMode::Opaque);
        assert!(style.secondary_color.is_none());
    }

    #[test]
    fn dual_directional_has_two_colors() {
        let dark = Color::srgb(0.3, 0.2, 0.1);
        let light = Color::srgb(0.96, 0.8, 0.69);
        let style = Style::dual_directional(dark, light, Vec3::Y);
        assert_eq!(style.color_mode, ColorMode::DualDirectional);
        assert_eq!(style.color, dark);
        assert_eq!(style.secondary_color, Some(light));
    }

    #[test]
    fn dual_directional_normalizes_direction() {
        let style = Style::dual_directional(
            Color::srgb(0.0, 0.0, 0.0),
            Color::srgb(1.0, 1.0, 1.0),
            Vec3::new(3.0, 4.0, 0.0),
        );
        let len = style.direction.length();
        assert!((len - 1.0).abs() < 0.001, "Direction should be normalized");
    }

    #[test]
    fn transparent_style_has_correct_blend_mode() {
        let style = Style::transparent(Color::srgba(1.0, 0.0, 0.0, 0.5));
        assert_eq!(style.blend_mode, BlendMode::Transparent);
    }

    #[test]
    fn styles_default_to_oklab() {
        assert_eq!(Style::opaque(Color::WHITE).space, MixSpace::Oklab);
        let g = Style::dual_directional_up(Color::BLACK, Color::WHITE);
        assert_eq!(g.space, MixSpace::Oklab);
        assert_eq!(g.build().extension.uniforms.flags.w, 0.0);
    }

    #[test]
    fn build_encodes_mix_space() {
        for space in MixSpace::ALL {
            let m = Style::dual_radial(Color::BLACK, Color::WHITE)
                .with_mix_space(space)
                .build();
            assert_eq!(m.extension.uniforms.flags.w, space.gpu_code());
        }
    }

    #[test]
    fn lerp_mixes_colors_in_self_space() {
        let a = Style::dual_directional_up(Color::srgb(1.0, 0.0, 0.0), Color::srgb(0.0, 0.0, 1.0))
            .with_mix_space(MixSpace::Oklch);
        let b = Style::dual_directional_up(Color::srgb(0.0, 1.0, 0.0), Color::srgb(1.0, 1.0, 0.0));
        let mid = a.lerp(&b, 0.5);
        assert_eq!(mid.space, MixSpace::Oklch);
        assert_eq!(mid.color, MixSpace::Oklch.mix(a.color, b.color, 0.5),);
        let close = |x: Color, y: Color| {
            let (x, y) = (x.to_srgba(), y.to_srgba());
            (x.red - y.red).abs() + (x.green - y.green).abs() + (x.blue - y.blue).abs() < 1e-3
        };
        let (l0, l1) = (a.lerp(&b, 0.0), a.lerp(&b, 1.0));
        assert!(close(l0.color, a.color));
        assert!(close(
            l1.secondary_color.unwrap(),
            b.secondary_color.unwrap()
        ));
    }

    #[test]
    fn lerp_snaps_discrete_fields() {
        let a = Style::opaque(Color::WHITE);
        let b = Style::transparent(Color::BLACK).with_shape_type(ShapeType::Disc);
        assert_eq!(a.lerp(&b, 0.25).blend_mode, BlendMode::Opaque);
        assert_eq!(a.lerp(&b, 0.75).blend_mode, BlendMode::Transparent);
        assert_eq!(a.lerp(&b, 0.75).shape_type, ShapeType::Disc);
    }

    #[test]
    fn lerp_blends_dash_parameters() {
        let a = Style::opaque(Color::WHITE).with_dash(Dash::fixed(8, 0.2));
        let b = Style::opaque(Color::WHITE).with_dash(Dash::fixed(16, 0.6));
        let mid = a.lerp(&b, 0.25).dash.unwrap();
        assert_eq!(mid.count, 8);
        assert!((mid.spacing - 0.3).abs() < 1e-6);
        let none = Style::opaque(Color::WHITE);
        assert!(a.lerp(&none, 0.25).dash.is_some());
        assert!(a.lerp(&none, 0.75).dash.is_none());
    }

    #[test]
    fn lerp_direction_stays_normalized() {
        let a = Style::dual_directional(Color::BLACK, Color::WHITE, Vec3::X);
        let b = Style::dual_directional(Color::BLACK, Color::WHITE, Vec3::NEG_X);
        let mid = a.lerp(&b, 0.5);
        assert!((mid.direction.length() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn styles_compare_by_value() {
        let a = Style::dual_directional_up(Color::BLACK, Color::WHITE).with_metallic(0.5);
        assert_eq!(a, a.clone());
        assert_ne!(a, a.clone().with_metallic(0.6));
        assert_ne!(a, a.clone().with_dash(Dash::fixed(4, 0.2)));
        assert_eq!(Dash::fixed(4, 0.2), Dash::fixed(4, 0.2));
        assert_eq!(a.cache_hash(), a.clone().cache_hash());
        assert_eq!(
            crate::appearance::AppearanceSnapshot::color_pulse(1.0, 0.5),
            crate::appearance::AppearanceSnapshot::color_pulse(1.0, 0.5)
        );
    }

    #[test]
    fn shaded_darkens_the_shadow_side() {
        let lit = Color::srgb(0.8, 0.6, 0.4);
        let s = Style::shaded(lit, 0.35);
        assert_eq!(s.color_mode, ColorMode::DualDirectional);
        assert_eq!(s.secondary_color, Some(lit));
        let (dark, light) = (s.color.to_linear(), lit.to_linear());
        assert!((dark.red - light.red * 0.35).abs() < 1e-5);
        assert!((dark.blue - light.blue * 0.35).abs() < 1e-5);
        assert_eq!(dark.alpha, light.alpha);
        // Out-of-range and NaN factors are tamed.
        assert_eq!(Style::shaded(lit, 3.0).color.to_linear(), light);
        assert_eq!(Style::shaded(lit, f32::NAN).color.to_linear(), light);
    }

    #[test]
    fn pbr_fields_reach_the_material_and_blend() {
        let rough = Style::opaque(Color::WHITE);
        assert_eq!(rough.build().base.perceptual_roughness, 0.7);
        let a = Style::opaque(Color::WHITE)
            .with_perceptual_roughness(0.2)
            .with_metallic(1.0)
            .with_emissive(LinearRgba::rgb(2.0, 0.0, 0.0));
        let m = a.build();
        assert_eq!(m.base.perceptual_roughness, 0.2);
        assert_eq!(m.base.metallic, 1.0);
        assert_eq!(m.base.emissive, LinearRgba::rgb(2.0, 0.0, 0.0));

        let b = Style::opaque(Color::BLACK)
            .with_perceptual_roughness(1.0)
            .with_metallic(0.0)
            .with_emissive(LinearRgba::BLACK);
        let mid = a.lerp(&b, 0.5).build();
        assert!((mid.base.perceptual_roughness - 0.6).abs() < 1e-6);
        assert!((mid.base.metallic - 0.5).abs() < 1e-6);
        assert!((mid.base.emissive.red - 1.0).abs() < 1e-6);
        // A style without overrides blends from the constructor default.
        let from_default = Style::opaque(Color::WHITE).lerp(&b, 0.5).build();
        assert!((from_default.base.perceptual_roughness - 0.85).abs() < 1e-6);
        assert_eq!(a.lerp(&b, 0.0).metallic, 1.0);
    }

    #[test]
    fn direction_space_is_encoded_and_documented_default_is_world() {
        let world = Style::dual_directional(Color::BLACK, Color::WHITE, Vec3::Z);
        assert_eq!(world.direction_space, DirectionSpace::World);
        assert_eq!(world.build().extension.uniforms.direction.w, 0.0);
        let local = world.with_direction_space(DirectionSpace::Local);
        let u = local.build().extension.uniforms;
        assert_eq!(u.direction.w, 1.0);
        assert_eq!(
            (u.direction.x, u.direction.y, u.direction.z),
            (0.0, 0.0, 1.0)
        );
    }

    #[test]
    fn pattern_space_defaults_to_local_and_packs_world_without_growing_uniforms() {
        use bevy::render::render_resource::ShaderType;
        use crate::material::GradMeshUniformBuffer;

        // Uniform buffer size must stay strictly 15 * 16 = 240 bytes.
        assert_eq!(<GradMeshUniformBuffer as ShaderType>::min_size().get(), 240);
        assert_eq!(std::mem::size_of::<GradMeshUniformBuffer>(), 240);

        // Default pattern space is Local (`noise.z == 0.0`) for backwards compatibility.
        let default_style = Style::opaque(Color::WHITE)
            .with_noise(4.0, 0.35)
            .with_stripes(Vec3::X, 2.5, 0.2);
        assert_eq!(default_style.pattern_space, DirectionSpace::Local);
        let u_local = default_style.build_uniforms();
        assert_eq!(u_local.noise.as_array(), [4.0, 0.35, 0.0, 0.0]);
        assert_eq!(u_local.stripes.as_array(), [1.0, 0.0, 0.0, 2.5]);
        assert_eq!(u_local.stripes_amount.as_array(), [0.2, 0.0, 0.0, 0.0]);

        // World pattern space packs into `noise.z == 1.0` regardless of builder call order
        // and works for noise-only, stripes-only, and combined styles.
        let world_after = default_style.clone().with_pattern_space(DirectionSpace::World);
        let world_before = Style::opaque(Color::WHITE)
            .with_pattern_space(DirectionSpace::World)
            .with_stripes(Vec3::X, 2.5, 0.2)
            .with_noise(4.0, 0.35);
        assert_eq!(world_after, world_before);
        assert_eq!(world_after.cache_hash(), world_before.cache_hash());
        assert_ne!(world_after, default_style);
        assert_ne!(world_after.cache_hash(), default_style.cache_hash());

        let u_world = world_after.build_uniforms();
        assert_eq!(u_world.noise.as_array(), [4.0, 0.35, 1.0, 0.0]);

        // Stripes-only with DirectionSpace::World still sets `noise.z == 1.0` while `noise.y == 0.0`.
        let stripes_world = Style::opaque(Color::WHITE)
            .with_stripes(Vec3::Y, 3.0, 0.5)
            .with_pattern_space(DirectionSpace::World);
        assert_eq!(stripes_world.build_uniforms().noise.as_array(), [0.0, 0.0, 1.0, 0.0]);

        #[cfg(feature = "pbr")]
        {
            use crate::material_interning::{GradMeshMaterialKey, GradMeshMaterialPool};

            assert_eq!(default_style.build().extension.uniforms.noise, u_local.noise);
            assert_eq!(world_after.build().extension.uniforms.noise, u_world.noise);
            assert_eq!(stripes_world.build().extension.uniforms.noise.as_array(), [0.0, 0.0, 1.0, 0.0]);

            // Material key & pool round-trip separates Local vs World and deduplicates equal World styles.
            let key_local = GradMeshMaterialKey::from_uniforms(&u_local);
            let key_world = GradMeshMaterialKey::from_uniforms(&u_world);
            assert_ne!(key_local, key_world);
            assert_eq!(key_world.build().extension.uniforms.noise.z, 1.0);

            let mut pool = GradMeshMaterialPool::default();
            let mut assets = Assets::<GradMeshMaterial>::default();
            let h_local = pool.get_or_add(&default_style, &mut assets);
            let h_world1 = pool.get_or_add(&world_after, &mut assets);
            let h_world2 = pool.get_or_add(&world_before, &mut assets);
            assert_ne!(h_local, h_world1);
            assert_eq!(h_world1, h_world2);
        }

        // Shader source contract: `gradmesh.wesl` branches on `gradmesh.noise.z` without eager `select`.
        let shader_src = include_str!("../shader/gradmesh.wesl");
        assert!(shader_src.contains("if (gradmesh.noise.z <= 0.5)"));
        assert!(shader_src.contains("value_noise(pattern_pos * max(gradmesh.noise.x, 0.0001))"));
        assert!(shader_src.contains("dot(pattern_pos, gradmesh.stripes.xyz)"));
    }

    #[test]
    fn with_alpha_scales_both_colors_and_blends() {
        let s = Style::shaded(Color::srgb(1.0, 1.0, 1.0), 0.5).with_alpha(0.5);
        assert_eq!(s.color.alpha(), 0.5);
        assert_eq!(s.secondary_color.unwrap().alpha(), 0.5);
        assert!(s.is_translucent());
        assert!(!s.casts_shadows());
        let m = s.build();
        assert_eq!(m.base.alpha_mode, AlphaMode::Blend);
        assert_eq!(m.extension.uniforms.color.w, 0.5);
        assert_eq!(m.extension.uniforms.secondary_color.w, 0.5);
        assert_eq!(m.extension.uniforms.flags.y, 1.0);

        // Alpha multiplies and lerp fades it.
        let faded = s.clone().with_alpha(0.5);
        assert!((faded.color.alpha() - 0.25).abs() < 1e-6);
        let opaque = Style::shaded(Color::WHITE, 0.5);
        let mid = opaque.lerp(&s, 0.5);
        assert!(
            (mid.color.alpha() - 0.75).abs() < 1e-3,
            "{}",
            mid.color.alpha()
        );

        // Single-colour opaque styles switch to the transparent blend mode.
        let single = Style::opaque(Color::WHITE).with_alpha(0.4);
        assert_eq!(single.blend_mode, BlendMode::Transparent);
        assert!((single.build().extension.uniforms.color.w - 0.4).abs() < 1e-6);
        assert_eq!(
            Style::opaque(Color::WHITE).with_alpha(1.0).blend_mode,
            BlendMode::Opaque
        );
        assert!(Style::opaque(Color::WHITE).casts_shadows());
    }

    #[test]
    fn pool_shares_materials_between_equal_styles() {
        use crate::material_interning::GradMeshMaterialPool;
        let mut pool = GradMeshMaterialPool::default();
        let mut assets = Assets::<GradMeshMaterial>::default();
        let a = Style::shaded(Color::srgb(0.5, 0.5, 0.5), 0.4);
        let h1 = pool.get_or_add(&a, &mut assets);
        let h2 = pool.get_or_add(&a.clone(), &mut assets);
        let h3 = pool.get_or_add(&a.clone().with_metallic(1.0), &mut assets);
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);
        assert_eq!(assets.len(), 2);
        assert_eq!(pool.hits(), 1);
        assert_eq!(pool.misses(), 2);
    }

    #[test]
    fn dual_radial_style() {
        let style = Style::dual_radial(Color::srgb(1.0, 1.0, 1.0), Color::srgb(0.0, 0.0, 0.0));
        assert_eq!(style.color_mode, ColorMode::DualRadial);
    }
}

#[cfg(test)]
mod height_band_tests {
    use super::*;

    const GRASS: Color = Color::srgb(0.2, 0.6, 0.2);
    const ROCK: Color = Color::srgb(0.5, 0.5, 0.5);
    const SNOW: Color = Color::srgb(0.95, 0.95, 1.0);

    fn terrain() -> Style {
        Style::opaque(Color::WHITE).with_height_bands(&[(0.0, GRASS), (1.0, ROCK), (2.0, SNOW)])
    }

    #[test]
    fn bands_are_sorted_and_padded() {
        let s = Style::opaque(Color::WHITE).with_height_bands(&[(2.0, SNOW), (0.0, GRASS), (1.0, ROCK)]);
        assert_eq!(s.color_mode, ColorMode::HeightBands);
        let b = s.height_bands.unwrap();
        assert_eq!(b.count, 3);
        assert_eq!(b.heights, [0.0, 1.0, 2.0, f32::MAX]);
        assert_eq!(b.colors[0], GRASS.to_linear());
        assert_eq!(b.colors[2], SNOW.to_linear());
        // The unused slot repeats the last band.
        assert_eq!(b.colors[3], SNOW.to_linear());
    }

    #[test]
    fn empty_bands_change_nothing() {
        let plain = Style::opaque(Color::WHITE);
        assert_eq!(plain.clone().with_height_bands(&[]), plain);
    }

    #[test]
    fn uniforms_carry_the_bands() {
        let u = terrain().build_uniforms();
        assert_eq!(u.flags.x, 3.0);
        assert_eq!(u.band_heights.as_array(), [0.0, 1.0, 2.0, f32::MAX]);
        let rock = ROCK.to_linear();
        assert_eq!(u.bands[1].as_array(), [rock.red, rock.green, rock.blue, rock.alpha]);
        // Other styles leave the band slots empty and the mode code alone.
        let single = Style::opaque(ROCK).build_uniforms();
        assert_eq!(single.flags.x, 0.0);
        assert_eq!(single.band_heights.as_array(), [0.0; 4]);
    }

    #[cfg(feature = "pbr")]
    #[test]
    fn built_material_matches_the_uniforms() {
        let style = terrain();
        let material = style.build();
        assert_eq!(material.extension.uniforms.flags.x, 3.0);
        assert_eq!(
            material.extension.uniforms.band_heights,
            style.build_uniforms().band_heights
        );
    }

    #[test]
    fn different_bands_are_different_styles() {
        let a = terrain();
        let b = Style::opaque(Color::WHITE).with_height_bands(&[(0.0, GRASS), (1.5, ROCK), (2.0, SNOW)]);
        assert_ne!(a, b);
        assert_ne!(a.cache_hash(), b.cache_hash());
        assert_eq!(a.cache_hash(), terrain().cache_hash());
    }

    #[test]
    fn lerp_blends_band_colours_and_heights() {
        let a = terrain();
        let b = Style::opaque(Color::WHITE).with_height_bands(&[(0.0, SNOW), (3.0, ROCK), (4.0, GRASS)]);
        // The endpoints keep the bands exactly (the plain colour may change colour
        // space, which `Style::lerp` always does).
        assert_eq!(a.lerp(&b, 0.0).height_bands, a.height_bands);
        assert_eq!(a.lerp(&b, 1.0).height_bands, b.height_bands);
        let mid = a.lerp(&b, 0.5).height_bands.unwrap();
        assert_eq!(mid.heights[..3], [0.0, 2.0, 3.0]);
        assert_eq!(mid.heights[3], f32::MAX);
    }

    #[test]
    fn more_than_four_bands_keep_the_lowest_four_in_every_build() {
        // Given out of order: the lowest four by height stay, whatever the order.
        let five: Vec<(f32, Color)> = [4.0, 0.0, 3.0, 1.0, 2.0].iter().map(|&h| (h, GRASS)).collect();
        let b = Style::opaque(Color::WHITE).with_height_bands(&five).height_bands.unwrap();
        assert_eq!(b.count, 4);
        assert_eq!(b.heights, [0.0, 1.0, 2.0, 3.0]);
    }

    fn land(top: f32) -> crate::shape::Shape {
        use bevy::math::{UVec2, Vec2};
        // Heights 0 and `top`, with skirts hanging 0.1 * 10 = 1 below.
        let heights: std::sync::Arc<[f32]> = vec![0.0, top, 0.0, top].into();
        crate::shape::Shape::heightfield(heights, UVec2::new(2, 2), Vec2::splat(10.0))
    }

    fn palette(shape: &crate::shape::Shape, transform: &bevy::transform::components::Transform) -> Style {
        Style::opaque(Color::WHITE).with_height_bands_on(&[(0.0, GRASS), (0.5, ROCK), (1.0, SNOW)], shape, transform)
    }

    #[test]
    fn relative_bands_follow_the_land_not_its_skirts() {
        use bevy::transform::components::Transform;
        let b = palette(&land(8.0), &Transform::IDENTITY).height_bands.unwrap();
        // The land spans 0..8; the skirts (down to -1) do not count.
        assert_eq!(b.count, 3);
        assert_eq!(b.heights[..3], [0.0, 4.0, 8.0]);
    }

    #[test]
    fn rescaled_heights_keep_the_look() {
        use bevy::transform::components::Transform;
        let low = palette(&land(8.0), &Transform::IDENTITY).height_bands.unwrap();
        let tall = palette(&land(80.0), &Transform::IDENTITY).height_bands.unwrap();
        assert_eq!(tall.heights[..3], [0.0, 40.0, 80.0]);
        assert_eq!(low.colors, tall.colors);
        // The same land scaled by its transform lands on the same world heights.
        let scaled = palette(&land(8.0), &Transform::from_scale(Vec3::new(1.0, 10.0, 1.0)))
            .height_bands
            .unwrap();
        assert_eq!(scaled.heights[..3], [0.0, 40.0, 80.0]);
        // And a lifted placement moves the bands with it.
        let lifted = palette(&land(8.0), &Transform::from_xyz(0.0, 100.0, 0.0)).height_bands.unwrap();
        assert_eq!(lifted.heights[..3], [100.0, 104.0, 108.0]);
    }

    #[test]
    fn fractions_outside_the_range_reach_past_the_land() {
        use bevy::transform::components::Transform;
        let s = Style::opaque(Color::WHITE).with_height_bands_on(
            &[(-0.5, GRASS), (1.5, SNOW)],
            &land(8.0),
            &Transform::IDENTITY,
        );
        assert_eq!(s.height_bands.unwrap().heights[..2], [-4.0, 12.0]);
    }

    #[test]
    fn bands_in_an_explicit_range_agree_between_chunks() {
        let bands = [(0.0, GRASS), (0.5, ROCK), (1.0, SNOW)];
        // Two chunks of one terrain with different local heights get the same
        // bands from the terrain's range, which `with_height_bands_on` would not give.
        let a = Style::opaque(Color::WHITE).with_height_bands_in(&bands, -10.0, 30.0);
        let b = Style::opaque(Color::WHITE).with_height_bands_in(&bands, -10.0, 30.0);
        assert_eq!(a, b);
        assert_eq!(a.height_bands.unwrap().heights[..3], [-10.0, 10.0, 30.0]);
        // Fractions outside the range reach past it.
        let past = Style::opaque(Color::WHITE).with_height_bands_in(&[(-0.5, GRASS), (1.5, SNOW)], 0.0, 8.0);
        assert_eq!(past.height_bands.unwrap().heights[..2], [-4.0, 12.0]);
        // A bad range collapses to its lowest point instead of producing NaN.
        for (lo, hi) in [(5.0, 5.0), (5.0, 1.0), (5.0, f32::NAN), (f32::NAN, 1.0)] {
            let s = Style::opaque(Color::WHITE).with_height_bands_in(&bands, lo, hi).height_bands.unwrap();
            assert!(s.heights[..3].iter().all(|h| h.is_finite()), "{lo} {hi}");
        }
    }

    #[test]
    fn a_flat_or_empty_shape_collapses_the_bands_to_its_height() {
        use bevy::transform::components::Transform;
        let flat = palette(&land(0.0), &Transform::IDENTITY).height_bands.unwrap();
        assert_eq!(flat.heights[..3], [0.0, 0.0, 0.0]);
        let empty = palette(&crate::shape::Shape::from_mesh(
            std::sync::Arc::new(bevy::mesh::Mesh::new(
                bevy::mesh::PrimitiveTopology::TriangleList,
                bevy_asset::RenderAssetUsages::default(),
            )),
            1,
        ), &Transform::IDENTITY)
        .height_bands
        .unwrap();
        assert!(empty.heights[..3].iter().all(|h| h.is_finite()));
    }
}

#[cfg(test)]
mod proptest_tests {
    use super::*;
    use proptest::prelude::*;

    /// Two colours are close enough to be considered equal after a colour-space round-trip.
    fn color_close(a: &Color, b: &Color) -> bool {
        let (a, b) = (a.to_srgba(), b.to_srgba());
        (a.red - b.red).abs() < 1e-3
            && (a.green - b.green).abs() < 1e-3
            && (a.blue - b.blue).abs() < 1e-3
            && (a.alpha - b.alpha).abs() < 1e-3
    }

    /// Generate a random sRGB colour component in [0, 1].
    fn color_component() -> impl Strategy<Value = f32> {
        (0.0f32..=1.0f32).prop_map(|v| v)
    }

    /// Generate a random sRGB colour.
    fn random_color() -> impl Strategy<Value = Color> {
        (
            color_component(),
            color_component(),
            color_component(),
            color_component(),
        )
            .prop_map(|(r, g, b, a)| Color::srgba(r, g, b, a))
    }

    /// Generate a random unit direction vector.
    fn random_direction() -> impl Strategy<Value = Vec3> {
        (0.0f32..=std::f32::consts::TAU, 0.0f32..=std::f32::consts::PI)
            .prop_map(|(theta, phi)| {
                let sin_phi = phi.sin();
                Vec3::new(sin_phi * theta.cos(), phi.sin(), sin_phi * theta.sin())
                    .normalize_or(Vec3::Y)
            })
    }

    /// Generate a random `DirectionSpace`.
    fn random_direction_space() -> impl Strategy<Value = DirectionSpace> {
        prop_oneof![Just(DirectionSpace::World), Just(DirectionSpace::Local)]
    }

    /// Generate a simple random style (`opaque` or `dual_directional`, with optional `pattern_space`/noise/stripes).
    fn random_style() -> impl Strategy<Value = Style> {
        (
            prop_oneof![
                2 => (random_color(), random_direction())
                    .prop_map(|(color, direction)| Style::opaque(color).with_direction(direction)),
                2 => (random_color(), random_color(), random_direction())
                    .prop_map(|(dark, light, direction)| Style::dual_directional(dark, light, direction)),
            ],
            random_direction_space(),
            random_direction_space(),
            prop::option::of((0.1f32..10.0, 0.0f32..=1.0)),
            prop::option::of((random_direction(), 0.1f32..10.0, 0.0f32..=1.0)),
        )
            .prop_map(|(mut s, dir_space, pat_space, noise, stripes)| {
                s = s.with_direction_space(dir_space).with_pattern_space(pat_space);
                if let Some((scale, amount)) = noise {
                    s = s.with_noise(scale, amount);
                }
                if let Some((dir, freq, amount)) = stripes {
                    s = s.with_stripes(dir, freq, amount);
                }
                s
            })
    }

    proptest! {
        #[test]
        /// Lens law 1: lerp at t=0 returns self (colours may differ slightly due to colour-space round-trip).
        fn lerp_t0_is_self(
            a in random_style(),
            b in random_style(),
        ) {
            let result = a.lerp(&b, 0.0);

            // Colours may shift slightly due to colour-space conversion
            prop_assert!(color_close(&result.color, &a.color),
                "color mismatch at t=0: {:?} vs {:?}", result.color, a.color);

            // Secondary colour: lerp always creates Some when either endpoint has it,
            // but the colour value at t=0 should match a's colour (or a.color if a has None).
            if let Some(ref r) = result.secondary_color {
                let expected = a.secondary_color.unwrap_or(a.color);
                prop_assert!(color_close(r, &expected),
                    "secondary_color value mismatch at t=0: {:?} vs {:?}", r, expected);
            }

            // Discrete fields must match exactly
            prop_assert_eq!(result.blend_mode, a.blend_mode, "blend_mode mismatch at t=0");
            prop_assert_eq!(result.color_mode, a.color_mode, "color_mode mismatch at t=0");
            prop_assert_eq!(result.direction_space, a.direction_space, "direction_space mismatch at t=0");
            prop_assert_eq!(result.pattern_space, a.pattern_space, "pattern_space mismatch at t=0");
            prop_assert_eq!(result.space, a.space, "space mismatch at t=0");
            prop_assert_eq!(result.shape_type, a.shape_type, "shape_type mismatch at t=0");

            // Continuous fields
            prop_assert!((result.direction - a.direction).length() < 1e-5,
                "direction mismatch at t=0: {:?} vs {:?}", result.direction, a.direction);
            prop_assert!((result.metallic - a.metallic).abs() < 1e-6,
                "metallic mismatch at t=0");

            // Optional fields
            prop_assert_eq!(result.perceptual_roughness, a.perceptual_roughness,
                "perceptual_roughness mismatch at t=0");
            prop_assert_eq!(result.dash, a.dash, "dash mismatch at t=0");
            prop_assert_eq!(result.noise, a.noise, "noise mismatch at t=0");
            prop_assert_eq!(result.stripes, a.stripes, "stripes mismatch at t=0");
            prop_assert_eq!(result.rim, a.rim, "rim mismatch at t=0");
            prop_assert_eq!(result.height_bands, a.height_bands, "height_bands mismatch at t=0");
        }
    }

    proptest! {
        #[test]
        /// Lens law 2: lerp at t=1 returns other (except space stays self.space).
        fn lerp_t1_is_other(
            a in random_style(),
            b in random_style(),
        ) {
            let result = a.lerp(&b, 1.0);

            // Colours may shift slightly
            prop_assert!(color_close(&result.color, &b.color),
                "color mismatch at t=1: {:?} vs {:?}", result.color, b.color);

            // Secondary colour: lerp always creates Some when either endpoint has it,
            // but the colour value at t=1 should match b's colour (or b.color if b has None).
            if let Some(ref r) = result.secondary_color {
                let expected = b.secondary_color.unwrap_or(b.color);
                prop_assert!(color_close(r, &expected),
                    "secondary_color value mismatch at t=1: {:?} vs {:?}", r, expected);
            }

            // Discrete fields follow other
            prop_assert_eq!(result.blend_mode, b.blend_mode, "blend_mode mismatch at t=1");
            prop_assert_eq!(result.color_mode, b.color_mode, "color_mode mismatch at t=1");
            prop_assert_eq!(result.direction_space, b.direction_space, "direction_space mismatch at t=1");
            prop_assert_eq!(result.pattern_space, b.pattern_space, "pattern_space mismatch at t=1");
            prop_assert_eq!(result.shape_type, b.shape_type, "shape_type mismatch at t=1");

            // Space always stays self.space (documented behaviour)
            prop_assert_eq!(result.space, a.space, "space should stay self.space at t=1");

            // Continuous fields
            prop_assert!((result.direction - b.direction).length() < 1e-5,
                "direction mismatch at t=1");
            prop_assert!((result.metallic - b.metallic).abs() < 1e-6,
                "metallic mismatch at t=1");

            // Optional fields
            prop_assert_eq!(result.perceptual_roughness, b.perceptual_roughness,
                "perceptual_roughness mismatch at t=1");
            prop_assert_eq!(result.dash, b.dash, "dash mismatch at t=1");
            prop_assert_eq!(result.noise, b.noise, "noise mismatch at t=1");
            prop_assert_eq!(result.stripes, b.stripes, "stripes mismatch at t=1");
            prop_assert_eq!(result.rim, b.rim, "rim mismatch at t=1");
            prop_assert_eq!(result.height_bands, b.height_bands, "height_bands mismatch at t=1");
        }
    }

    proptest! {
        #[test]
        /// Symmetry: a.lerp(b, t) and b.lerp(a, 1-t) produce equivalent continuous values.
        fn lerp_symmetry(
            a in random_style(),
            b in random_style(),
            t in 0.0f32..=1.0f32,
        ) {
            let ab = a.lerp(&b, t);
            let ba = b.lerp(&a, 1.0 - t);

            // Colours should be close
            prop_assert!(color_close(&ab.color, &ba.color),
                "color asymmetry at t={}: {:?} vs {:?}", t, ab.color, ba.color);

            // Direction should be close (both normalized)
            prop_assert!((ab.direction - ba.direction).length() < 1e-4,
                "direction asymmetry at t={}", t);

            // Metallic should match
            prop_assert!((ab.metallic - ba.metallic).abs() < 1e-6,
                "metallic asymmetry at t={}", t);
        }
    }

    proptest! {
        #[test]
        /// Direction is always normalized after lerp.
        fn lerp_direction_normalized(
            a in random_style(),
            b in random_style(),
            t in 0.0f32..=1.0f32,
        ) {
            let result = a.lerp(&b, t);
            let len = result.direction.length();
            prop_assert!((len - 1.0).abs() < 1e-5,
                "direction not normalized: length={} at t={}", len, t);
        }
    }

    proptest! {
        #[test]
        /// Metallic stays in [0, 1] after lerp.
        fn lerp_metallic_in_range(
            a in random_style(),
            b in random_style(),
            t in 0.0f32..=1.0f32,
        ) {
            let result = a.lerp(&b, t);
            prop_assert!(result.metallic >= 0.0 && result.metallic <= 1.0,
                "metallic out of range: {} at t={}", result.metallic, t);
        }
    }

    proptest! {
        #[test]
        /// Perceptual roughness, when present, stays in [0, 1].
        fn lerp_roughness_in_range(
            a_color in random_color(),
            a_dir in random_direction(),
            a_rough in 0.0f32..=1.0f32,
            b_color in random_color(),
            b_dir in random_direction(),
            b_rough in 0.0f32..=1.0f32,
            t in 0.0f32..=1.0f32,
        ) {
            let a = Style::opaque(a_color).with_direction(a_dir).with_perceptual_roughness(a_rough);
            let b = Style::opaque(b_color).with_direction(b_dir).with_perceptual_roughness(b_rough);
            let result = a.lerp(&b, t);
            if let Some(r) = result.perceptual_roughness {
                prop_assert!(r >= 0.0 && r <= 1.0,
                    "roughness out of range: {} at t={}", r, t);
            }
        }
    }

    #[test]
    fn cache_hash_distinguishes_emissive_unlit_and_cull_mode() {
        use bevy::render::render_resource::Face;

        let base = Style::opaque(Color::srgb(0.3, 0.4, 0.5));
        let e1 = base.clone().with_emissive(LinearRgba::rgb(1.0, 0.0, 0.0));
        let e2 = base.clone().with_emissive(LinearRgba::rgb(0.0, 1.0, 0.0));
        assert_ne!(e1.cache_hash(), e2.cache_hash());
        assert_ne!(base.cache_hash(), e1.cache_hash());

        let unlit = base.clone().with_unlit(true);
        assert_ne!(base.cache_hash(), unlit.cache_hash());

        let culled = base.clone().with_cull_mode(Some(Face::Back));
        assert_ne!(base.cache_hash(), culled.cache_hash());

        // Lerp follows nearer endpoint for discrete unlit and cull_mode.
        assert!(!base.lerp(&unlit, 0.25).unlit);
        assert!(base.lerp(&unlit, 0.75).unlit);
        assert_eq!(base.lerp(&culled, 0.25).cull_mode, None);
        assert_eq!(base.lerp(&culled, 0.75).cull_mode, Some(Face::Back));
    }

    #[cfg(feature = "pbr")]
    #[test]
    fn style_build_propagates_unlit_and_cull_mode() {
        use bevy::render::render_resource::Face;
        let mat = Style::opaque(Color::WHITE)
            .with_unlit(true)
            .with_cull_mode(Some(Face::Back))
            .build();
        assert!(mat.base.unlit);
        assert_eq!(mat.base.cull_mode, Some(Face::Back));
    }

    #[test]
    fn shader_supports_unlit_and_vertex_color_alpha() {
        let src = include_str!("../shader/gradmesh.wesl");
        assert!(src.contains("STANDARD_MATERIAL_FLAGS_UNLIT_BIT"));
        assert!(src.contains("alpha_w = alpha_w * in.color.a;"));
    }

    #[test]
    fn color_ramp_sorts_clamps_packs_and_lerps() {
        let stops = [
            (1.0, Color::srgb(1.0, 1.0, 0.0)),
            (0.0, Color::srgb(0.0, 0.0, 1.0)),
            (0.5, Color::srgb(0.0, 1.0, 0.5)),
        ];
        let s = Style::directional_ramp(&stops, Vec3::X);
        assert_eq!(s.color_mode, ColorMode::DirectionalRamp);
        let u = s.build_uniforms();
        assert_eq!(u.flags.x, 4.0);
        assert_eq!(u.band_heights.x, 0.0);
        assert_eq!(u.band_heights.y, 0.5);
        assert_eq!(u.band_heights.z, 1.0);
        assert_eq!(u.band_heights.w, 1.0);
        assert_eq!(std::mem::size_of_val(&u), 240);

        let ramp = s.color_ramp.unwrap();
        let c0 = ramp.sample(0.0, MixSpace::LinearRgb).to_srgba();
        let c1 = ramp.sample(1.0, MixSpace::LinearRgb).to_srgba();
        assert!((c0.blue - 1.0).abs() < 1e-4);
        assert!((c1.red - 1.0).abs() < 1e-4 && (c1.green - 1.0).abs() < 1e-4);

        let r = Style::radial_ramp(&stops);
        assert_eq!(r.build_uniforms().flags.x, 5.0);
        assert_ne!(s.cache_hash(), r.cache_hash());
    }

    #[test]
    fn relief_strength_packs_hashes_and_lerps() {
        let a = Style::opaque(Color::WHITE).with_noise(4.0, 0.2);
        let b = a.clone().with_relief_strength(0.8);
        assert_eq!(a.build_uniforms().stripes_amount.y, 0.0);
        assert!((b.build_uniforms().stripes_amount.y - 0.8).abs() < 1e-6);
        assert_ne!(a.cache_hash(), b.cache_hash());
        assert!((a.lerp(&b, 0.5).relief_strength - 0.4).abs() < 1e-6);
    }
}
